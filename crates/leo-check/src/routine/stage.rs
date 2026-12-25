//! Stage the routine check's existing nextest build. Never build again, or queue
//! under the staging guard. A refusal here means that no peer test was started.

use super::Inputs;
use crate::dispatch::{self, BuildInputs, Ready, Staging};
use crate::focus::{probe_peer, read_install, verdict};
use crate::manifest::{Binary, BuildScope, Manifest};
use crate::run::Spec;
use crate::share::SharePlan;
use crate::stage::{self, Peer, TreeFile};
use crate::util::{HashCache, sha256_hex};
use leo_paths::{Paths, config::Hosts, host::owns_addr};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

const MODEL: &str = "leo-model";

fn resident(status: &str, local: &str, peer: &str) -> Result<(), String> {
    verdict(dispatch::epoch_verdict(status))?;
    let ev = status
        .lines()
        .filter_map(|s| serde_json::from_str::<Value>(s).ok())
        .find(|v| v["event"] == "status")
        .ok_or("missing status event")?;
    let segments = ev["segments"].as_array().ok_or("unknown segment status")?;
    let epoch = ev["epoch"]["id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("missing epoch id")?;
    if segments.len() != 2
        || ![local, peer].into_iter().all(|name| {
            segments.iter().any(|s| {
                s["host"] == name
                    && s["live"] == true
                    && s["error"].is_null()
                    && s["epoch"] == epoch
                    && s["generation"].as_str().is_some_and(|g| !g.is_empty())
                    && s["generation"] == segments[0]["generation"]
            })
        })
    {
        return Err("no matching live segment on both hosts".into());
    }
    Ok(())
}

fn read(p: &Path) -> Result<String, String> {
    fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))
}

/// tools/check-stage.py --pin-tree runs before Cargo builds any test binary.
/// Match that inventory to a validated, hashed tree, then use the latter as
/// the baseline for every capture attempt (including .config/nextest.toml).
#[derive(Deserialize)]
struct TreePins {
    files: BTreeMap<String, [i128; 5]>,
}

fn stamp(m: fs::Metadata) -> [i128; 5] {
    [
        m.dev() as i128,
        m.ino() as i128,
        m.len() as i128,
        m.mtime() as i128 * 1_000_000_000 + m.mtime_nsec() as i128,
        m.ctime() as i128 * 1_000_000_000 + m.ctime_nsec() as i128,
    ]
}

fn baseline(ws: &Path, work: &Path, hashes: &mut HashCache) -> Result<Vec<TreeFile>, String> {
    let pins: TreePins = serde_json::from_str(&read(&work.join("tree.json"))?)
        .map_err(|e| format!("pre-build inventory: {e}"))?;
    let base = stage::tree(ws, hashes, true).map_err(|e| e.to_string())?;
    if pins.files.len() != base.len() || !pins.files.contains_key(".config/nextest.toml") {
        return Err("incomplete or changed pre-build inventory".into());
    }
    for f in &base {
        let name = f.rel();
        let now = fs::symlink_metadata(ws.join(name)).map_err(|e| format!("{name}: {e}"))?;
        if pins.files.get(name) != Some(&stamp(now)) {
            return Err(format!("{name} changed since the build started"));
        }
    }
    Ok(base)
}

/// --pin-build hashes these exact inputs before nextest lists the tests.
struct Build(BTreeMap<String, String>);

impl Build {
    fn check(&self, name: &str, bytes: &[u8]) -> Result<String, String> {
        let sha = sha256_hex(bytes);
        if self.0.get(name) != Some(&sha) {
            return Err(format!("{name} missing or changed since the build"));
        }
        Ok(sha)
    }

    fn audit(&self, name: &str, exe: &Path, roots: &[PathBuf]) -> Result<String, String> {
        let bytes = fs::read(exe).map_err(|e| format!("{}: {e}", exe.display()))?;
        let sha = self.check(name, &bytes)?;
        let findings = crate::audit::audit(&bytes, roots);
        if !findings.is_empty() {
            return Err(format!("{name} fails the audit: {}", findings.join("; ")));
        }
        Ok(sha)
    }

    fn metadata(&self, store: &Path, filter: String) -> Result<(Inputs, PathBuf), String> {
        let cargo = read(&store.join("cargo.json"))?;
        self.check("cargo.json", cargo.as_bytes())?;
        let bins = read(&store.join("bins.json"))?;
        self.check("bins.json", bins.as_bytes())?;
        let mut bins: Value = serde_json::from_str(&bins).map_err(|e| format!("bins.json: {e}"))?;
        let binaries = bins
            .get_mut("rust-binaries")
            .and_then(Value::as_object_mut)
            .ok_or("missing binaries")?;
        binaries.retain(|key, _| key == MODEL);
        let model = binaries
            .get(MODEL)
            .filter(|b| b["kind"] == "lib")
            .ok_or("missing leo-model lib")?;
        let path = model["binary-path"]
            .as_str()
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .ok_or("no absolute leo-model binary path")?;
        Ok((
            Inputs {
                cargo,
                bins: bins.to_string(),
                filter,
            },
            path,
        ))
    }
}

/// Nextest sets Cargo package variables from metadata. Only the ordinary
/// test overrides may cross, via env::runner_env and its path checks.
fn environment() -> Result<BTreeMap<String, String>, String> {
    let mut env = BTreeMap::new();
    for (name, value) in std::env::vars_os() {
        let Some(k) = name.to_str() else { continue };
        if k.starts_with("NEXTEST_") || k.starts_with("CARGO_TARGET_") && k.ends_with("_RUNNER") {
            return Err(format!("cannot reproduce {k} on the peer"));
        }
        if k.starts_with("LEO_") || k.starts_with("RUST_") {
            env.insert(
                k.to_string(),
                value.into_string().map_err(|_| format!("non-UTF-8 {k}"))?,
            );
        }
    }
    Ok(env)
}

pub(super) fn prepare(
    store: &Path,
    work: &Path,
    filter: &str,
) -> Result<(Peer, SharePlan), String> {
    let ws = std::env::current_dir().map_err(|e| e.to_string())?;
    let paths = Paths::from_env().map_err(|e| e.to_string())?;
    let cfg = Hosts::load(paths.config_file())?;
    let host = verdict(dispatch::config_verdict(&cfg, owns_addr))?;
    let local = &cfg.lock().name;
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    // Inspect residency with the same verified installation that runs segment
    // and verifies the grant. Only admission needs this build's new entry point.
    let mut hashes = HashCache::open(Some(paths.cache_dir().join("check/hashes.json")));
    let install = read_install(&paths)?;
    verdict(dispatch::local_install_verdict(&install, &mut hashes))?;
    let status = stage::run_bounded(
        &[
            install.alias("leoctl").to_string_lossy().into_owned(),
            "--json".into(),
            "status".into(),
        ],
        None,
        Duration::from_secs(30),
    )?;
    if status.code != 0 {
        return Err(format!("leoctl status exited {}", status.code));
    }
    resident(&status.stdout, local, &host.name)?;

    let base = baseline(&ws, work, &mut hashes)?;
    let build = Build(
        serde_json::from_str(&read(&work.join("build.json"))?)
            .map_err(|e| format!("build pins: {e}"))?,
    );
    let (routine, model) = build.metadata(store, filter.to_owned())?;
    let examples = store
        .ancestors()
        .nth(2)
        .ok_or("invalid store")?
        .join("debug/examples");
    let roots = crate::audit::roots(&ws);
    let sha = build.audit("leo-check", &me, &roots)?;
    let env = environment()?;
    let mut manifest = Manifest::default();
    let mut chunks = [Vec::new()];
    let mut inputs = BuildInputs {
        scope: BuildScope {
            whole: true,
            dirs: Default::default(),
        },
        shas: BTreeMap::new(),
    };
    for (key, exe) in [
        (MODEL, model),
        ("warm-test-gpu", examples.join("warm-test-gpu")),
        (
            "prepare-test-fixtures",
            examples.join("prepare-test-fixtures"),
        ),
        ("cargo-nextest", work.join("cargo-nextest")),
    ] {
        inputs
            .shas
            .insert(key.into(), Ok(build.audit(key, &exe, &roots)?));
        manifest.binaries.push(Binary {
            key: key.into(),
            package: MODEL.into(),
            exe: exe.clone(),
            cwd: ws.clone(),
            env: env.clone(),
            tests: vec![],
        });
        chunks[0].push(Spec {
            key: key.into(),
            unit: key.into(),
            program: exe,
            cwd: ws.clone(),
            args: vec![],
            env: None,
            names: vec![],
            doc: false,
        });
    }
    let guard = stage::cache::preparing(&paths)?;
    let peer = probe_peer(&host, &sha, &install)?;
    let ready = Ready::Focus {
        base: &base,
        bins: &inputs.bins()?,
    };
    let (fixtures, inv) = verdict(dispatch::peer_ready(
        &peer,
        &me,
        &sha,
        &ws,
        paths.data_dir(),
        &mut hashes,
        ready,
    ))?;
    // A low inventory reading can precede fixture handback. The peer checks
    // the slot under the grant, before repacking and again before warm-up.
    let staged = Staging {
        peer: &peer,
        inv: &inv,
        fixtures: &fixtures,
        ws: &ws,
        manifest: &manifest,
        roots: &roots,
        base: &base,
        inputs: &inputs,
        focused: true,
        routine: Some(&routine),
        self_sha: &sha,
    }
    .stage(&mut hashes, &chunks, &mut |s| eprintln!("{s}"))
    .map_err(|e| e.to_string())?;
    drop(guard);
    hashes.save();
    stage::cache::prune_if_alone(&paths, &peer, &sha);
    let plan = dispatch::share_plan(&peer, &staged.key, &staged.run_id, &sha, vec![300], local);
    Ok((peer, plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::process::Command;

    #[test]
    fn both_segments_must_be_live_in_one_committed_epoch() {
        let segment =
            |host: &str| json!({"host":host,"epoch":"e","generation":"g","live":true,"error":null});
        let good = json!({"event":"status","epoch":{"state":"committed","id":"e"},"lease_queue":[],
            "segments":[segment("host-a"),segment("host-b")]});
        let check = |ev: &Value| resident(&ev.to_string(), "host-b", "host-a");
        check(&good).unwrap();
        for (pointer, value) in [
            ("/segments/1/generation", json!("other")),
            ("/segments/0/live", json!(false)),
            ("/segments/0/error", json!("unreachable")),
            ("/segments/1/host", json!("host-a")),
            ("/segments/1/epoch", json!("stale")),
            ("/segments", json!([])),
            ("/lease_queue", Value::Null),
            ("/epoch/state", json!("none")),
        ] {
            let mut bad = good.clone();
            *bad.pointer_mut(pointer).unwrap() = value;
            assert!(check(&bad).is_err(), "{pointer}");
        }
    }

    #[test]
    fn metadata_keeps_just_the_library_and_refuses_changed_inputs() {
        let d = tempfile::tempdir().unwrap();
        let bins = json!({"rust-binaries":{"leo-model":{"kind":"lib","binary-path":"/m"}, "leo-model::other":{}},
            "rust-build-meta":{"target-directory":"/target"}}).to_string();
        let mut build = Build(BTreeMap::new());
        for (name, contents) in [("bins.json", bins.as_str()), ("cargo.json", "{}\n")] {
            fs::write(d.path().join(name), contents).unwrap();
            build.0.insert(name.into(), sha256_hex(contents.as_bytes()));
        }
        let metadata = || build.metadata(d.path(), "test(=one)".into());
        let (inputs, model) = metadata().unwrap();
        assert_eq!(model, Path::new("/m"));
        assert_eq!(inputs.cargo, "{}\n");
        assert_eq!(inputs.filter, "test(=one)");
        let pruned: Value = serde_json::from_str(&inputs.bins).unwrap();
        assert_eq!(pruned["rust-binaries"].as_object().unwrap().len(), 1);
        assert_eq!(pruned["rust-build-meta"]["target-directory"], "/target");
        fs::write(d.path().join("bins.json"), "{}").unwrap();
        assert!(metadata().unwrap_err().contains("bins.json"));
        fs::write(d.path().join("cargo.json"), "{}").unwrap();
        assert!(metadata().unwrap_err().contains("cargo.json"));
    }

    #[test]
    fn pin_before_build_covers_nextest_config_and_new_files() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        fs::create_dir_all(ws.join(".config")).unwrap();
        let config = ws.join(".config/nextest.toml");
        fs::write(&config, "original").unwrap();
        for args in [&["init", "-q"][..], &["add", "."]] {
            assert!(
                Command::new("git")
                    .args(args)
                    .current_dir(&ws)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        fs::write(ws.join("new"), "untracked").unwrap();
        let script = leo_paths::source_root().join("tools/check-stage.py");
        assert!(Command::new("python3").args(["-c", "import runpy, sys, pathlib; runpy.run_path(sys.argv[1])['pin_tree'](pathlib.Path(sys.argv[2]))"]).arg(script).arg(tmp.path()).current_dir(&ws)
            .status().unwrap().success());
        let mut hashes = HashCache::open(None);
        let mut verify = || baseline(&ws, tmp.path(), &mut hashes);
        assert_eq!(verify().unwrap().len(), 2);
        fs::write(&config, "modified").unwrap();
        assert!(verify().unwrap_err().contains("nextest.toml"));
        fs::remove_file(ws.join("new")).unwrap();
        assert!(verify().unwrap_err().contains("inventory"));
    }

    #[test]
    fn helper_audit_and_pin_must_agree_on_the_same_bytes() {
        let tmp = tempfile::tempdir().unwrap();
        let helper = tmp.path().join("warm-test-gpu");
        let macho = |data: &[u8]| crate::audit::tests::macho(0x0100_000c, data, &[], &[], false);
        let clean = macho(b"ok");
        fs::write(&helper, &clean).unwrap();
        let mut pins = Build(BTreeMap::from([("warm".into(), sha256_hex(&clean))]));
        let roots = [PathBuf::from("/workspace")];
        pins.audit("warm", &helper, &roots).unwrap();
        let bad = macho(b"/workspace/test.rs");
        fs::write(&helper, &bad).unwrap();
        assert!(
            pins.audit("warm", &helper, &roots)
                .unwrap_err()
                .contains("changed")
        );
        pins.0.insert("warm".into(), sha256_hex(&bad));
        assert!(
            pins.audit("warm", &helper, &roots)
                .unwrap_err()
                .contains("fails the audit")
        );
    }
}
