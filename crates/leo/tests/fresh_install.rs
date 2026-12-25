//! Fresh install through the real CLI with two temporary homes and a fake SSH transport.

mod common;
#[path = "common/lease_fx.rs"]
mod lease_fx;
#[path = "common/serve_fx.rs"]
mod serve_fx;

use common::*;
use lease_fx::{Lx, advert_a, advert_b, run};
use serve_fx::{Sx, coop, front_answers};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Output;

const BEGIN: &[&str] = &["epoch", "begin", "--frozen", "--timeout", "10"];
const END: &[&str] = &["epoch", "end", "--frozen", "--timeout", "10"];
const ACQUIRE: &[&str] = &[
    "acquire",
    "--timeout",
    "5",
    "--duration",
    "10",
    "--",
    "true",
];

fn ctl(x: &Lx, args: &[&str]) -> Output {
    let mut c = x.plain(x.e.bin("leoctl"));
    c.args(args);
    run(c)
}

fn ok(o: Output) -> Output {
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    o
}

/// Keep the fixture's mock executable and inputs, but start with neither applet links nor install records.
/// The remote home starts empty; move the synthetic weights back there after installing on it by sync.
fn install(x: &Lx) -> PathBuf {
    let inputs = x.e.t.join("remote-weights");
    fs::remove_file(x.e.state().join("install.txt")).unwrap();
    fs::remove_file(x.a_state().join("install.txt")).unwrap();
    fs::remove_dir_all(x.a.join(".local")).unwrap();
    fs::rename(&x.a, &inputs).unwrap();
    fs::create_dir(&x.a).unwrap();

    let config = fs::read(x.e.config_path()).unwrap();
    fs::remove_file(x.e.config_path()).unwrap();
    for alias in ALIASES {
        fs::remove_file(x.e.bin(alias)).unwrap();
    }
    let mut link = x.plain("/bin/bash");
    link.arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/link-aliases.sh"))
        .arg("--install")
        .arg(x.e.bin("leo").parent().unwrap());
    ok(run(link));
    for alias in ALIASES {
        assert_eq!(fs::read_link(x.e.bin(alias)).unwrap(), Path::new("leo"));
    }
    // Simulate editing a copy of the example with the fixture's host and model settings.
    let template = include_str!("../../../leo.example.toml");
    let edited = template
        .replace("10.0.0.1", "192.0.2.1")
        .replace("10.0.0.2", "127.0.0.1");
    let config = std::str::from_utf8(&config).unwrap();
    let mut skip_section = false;
    let edited = edited
        .lines()
        .filter_map(|line| {
            if line.starts_with('[') {
                skip_section = line == "[observability]";
            }
            if skip_section {
                return None;
            }
            let key = line.split_once(" = ").map(|(key, _)| key);
            match key {
                Some(
                    key @ ("model_dir" | "hf_snapshot" | "engram_dir" | "http" | "control"
                    | "serve_ttl_s"),
                ) => config
                    .lines()
                    .find(|l| l.split_once(" = ").is_some_and(|(k, _)| k == key)),
                _ => Some(line),
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(x.e.config_path(), edited).unwrap();
    assert_eq!(fs::read_dir(&x.a).unwrap().count(), 0);
    inputs
}

fn sync(x: &Lx, inputs: &Path) {
    ok(ctl(x, &["sync"]));
    assert!(x.e.state().join("install.txt").is_file());
    assert!(x.a_state().join("install.txt").is_file());
    assert_eq!(
        fs::read(x.e.config_path()).unwrap(),
        fs::read(x.a.join(".config/leo/leo.toml")).unwrap()
    );
    let config = fs::read_to_string(x.e.config_path()).unwrap();
    let (_, memory) = config.split_once("\n[memory]\n").unwrap();
    assert!(memory.lines().any(|l| l == "floor_gb = 16"), "{config}");
    for name in ["models", "hub"] {
        if inputs.join(name).is_dir() {
            fs::rename(inputs.join(name), x.a.join(name)).unwrap();
        }
    }
}

fn plan(x: &Lx) {
    let plan = ok(ctl(x, &["--json", "epoch", "plan"]));
    let ev = events_of(&plan.stdout);
    assert_eq!(ev.len(), 1, "{}", text(&plan));
    assert_eq!(ev[0]["ready"], true, "{}", text(&plan));
}

fn begin(x: &Lx) {
    ok(ctl(x, BEGIN));
    assert_eq!(x.status()["epoch"]["state"], "committed");
}

fn refuses_without_epoch(x: &Lx, args: &[&str]) {
    let before = x.trees();
    let o = ctl(x, args);
    assert_eq!(o.status.code(), Some(75), "{args:?}: {}", text(&o));
    assert!(
        text(&o).contains("leoctl epoch begin --frozen"),
        "{args:?}: {}",
        text(&o)
    );
    assert_eq!(x.trees(), before, "{args:?} changed the state");
}

#[test]
fn a_fresh_install_can_sync_and_plan() {
    let x = Lx::new();
    let inputs = install(&x);
    assert_eq!(x.status()["epoch"]["state"], "none");
    for args in [
        ACQUIRE,
        &["run", "--", "ok"],
        &["hold"],
        &["serve"],
        &["segment"],
        &["request-release", "1"],
    ] {
        refuses_without_epoch(&x, args);
    }
    assert!(!x.e.state().join("install.txt").exists());
    assert_eq!(fs::read_dir(&x.a).unwrap().count(), 0);
    sync(&x, &inputs);
    plan(&x);
}

#[test]
fn a_fresh_install_bootstraps_an_epoch() {
    let x = Lx::new();
    let inputs = install(&x);
    sync(&x, &inputs);
    begin(&x);
    ok(ctl(&x, ACQUIRE));
    ok(ctl(&x, END));
    assert_eq!(x.status()["epoch"]["state"], "none");
    refuses_without_epoch(&x, ACQUIRE);
}

#[test]
#[ignore = "check-long: fills synthetic weights and starts a cooperative front and two mock ranks"]
fn a_fresh_install_holds_and_serves_long() {
    let sx = Sx::new(0);
    let x = &sx.x;
    let inputs = install(x);
    sync(x, &inputs);
    plan(x);
    begin(x);

    let mut hold = sx.hold("600");
    assert_eq!(advert_b(x).as_deref(), Some(hold.1.as_str()));
    assert_eq!(advert_a(x).as_deref(), Some(hold.1.as_str()));
    let mut serve = coop(&sx, &[]);
    let started = serve.next();
    assert_eq!(started["event"], "started", "{started}");
    let ready = serve.next();
    assert_eq!(ready["event"], "ready", "{ready}\n{}", serve.stderr());
    assert_eq!(ready["url"], format!("http://127.0.0.1:{}/v1", sx.port()));
    front_answers(sx.port(), 200);

    ok(ctl(x, &["stop", "--service"]));
    assert_eq!(
        serve.wait(),
        Some(128 + libc::SIGTERM),
        "{}",
        serve.stderr()
    );
    sx.nothing_left();
    ok(ctl(x, &["request-release", "30"]));
    assert_eq!(hold.0.wait(), Some(0), "{}", hold.0.stderr());
    assert!(advert_a(x).is_none() && advert_b(x).is_none());
    ok(ctl(x, END));
    assert_eq!(x.status()["epoch"]["state"], "none");
}
