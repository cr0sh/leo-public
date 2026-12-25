//! Running one unit: one test process (`BIN [--exact NAME...] --logfile F`, or `cargo test --doc -p P -- --logfile
//! F` for doctests), its stderr passed through and read for GPU-lock waits, its pid and start time
//! registered while it runs (so a signal or a stop reaches exactly it), its logfile parsed against its test names.

use crate::logfile::{self, Record};
use crate::report::{Proc, Waits};
use crate::util::ProcId;
use leo_lock::test_gpu;
use leo_paths::host::status_code;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// How to run one unit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Spec {
    pub unit: String,
    pub key: String,
    pub program: PathBuf,
    /// Arguments before `--logfile F` (e.g. `--exact` and names, or cargo's doctest arguments up to `--`).
    pub args: Vec<String>,
    pub cwd: PathBuf,
    /// The whole environment (cleared first); None inherits this process's.
    pub env: Option<BTreeMap<String, String>>,
    /// The tests it runs.
    pub names: Vec<String>,
    /// rustdoc's doctests (`cargo test --doc`): results from every harness's printed lines, not a logfile
    /// ([`logfile::parse_pretty`]).
    #[serde(default)]
    pub doc: bool,
}

/// What a unit's process did.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ran {
    pub proc: Proc,
    /// The logfile's records, a verified memory refusal in place of an empty logfile, or a parse error.
    pub records: Result<Vec<Record>, String>,
}

/// The processes running now, for a signal or a stop.
pub type Registry = Arc<Mutex<BTreeSet<(i32, u64)>>>;

/// The `--exact` arguments of a filter (None: the whole executable, no filter).
pub fn exact_args(filter: Option<&[String]>) -> Vec<String> {
    match filter {
        None => Vec::new(),
        Some(names) => std::iter::once("--exact".to_string())
            .chain(names.iter().cloned())
            .collect(),
    }
}

fn elapsed_secs(elapsed: std::time::Duration) -> f64 {
    // Round just once. Adding fractional seconds to whole seconds can produce a value that
    // changes on a JSON round trip, invalidating the remote checksum for the entire selection.
    elapsed.as_nanos() as f64 / 1e9
}

/// Runs `spec` with its logfile at `log`; stdout goes to this process's stdout, or to its stderr with
/// `stdout_to_stderr` (when stdout carries a protocol); stderr is copied to this process's stderr. `on_start` gets
/// the process's identity before anything waits for it.
pub fn run(
    spec: &Spec,
    log: &Path,
    stdout_to_stderr: bool,
    reg: &Registry,
    on_start: &mut dyn FnMut(ProcId),
) -> std::io::Result<Ran> {
    let refusal = log.with_extension("refusal");
    for path in [log, &refusal] {
        if let Err(e) = std::fs::remove_file(path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            return Err(e);
        }
    }
    if let Some(dir) = log.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut c = Command::new(&spec.program);
    c.args(&spec.args)
        .current_dir(&spec.cwd)
        .stdin(Stdio::null());
    if spec.doc {
        c.args(["--color", "never"]).stdout(Stdio::piped());
    } else {
        c.arg("--logfile").arg(log);
    }
    if let Some(env) = &spec.env {
        c.env_clear().envs(env);
    }
    c.env(test_gpu::REFUSAL_ENV, &refusal);
    if stdout_to_stderr && !spec.doc {
        use std::os::fd::AsFd;
        c.stdout(Stdio::from(std::io::stderr().as_fd().try_clone_to_owned()?));
    }
    c.stderr(Stdio::piped());
    let t0 = Instant::now();
    let mut child = c.spawn()?;
    let id = ProcId::of(child.id() as i32).unwrap_or(ProcId {
        pid: child.id() as i32,
        start: 0,
    });
    reg.lock().unwrap().insert((id.pid, id.start));
    on_start(id);
    let printed = child.stdout.take().map(|out| {
        std::thread::spawn(move || {
            let mut text = String::new();
            let mut r = BufReader::new(out);
            let mut line = Vec::new();
            while r.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
                let _ = if stdout_to_stderr {
                    std::io::stderr().write_all(&line)
                } else {
                    std::io::stdout().write_all(&line)
                };
                text.push_str(&String::from_utf8_lossy(&line));
                line.clear();
            }
            text
        })
    });
    let err = child.stderr.take().expect("piped");
    let reader = std::thread::spawn(move || {
        let mut w = Waits::default();
        let mut r = BufReader::new(err);
        let mut line = Vec::new();
        while r.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
            w.feed(&String::from_utf8_lossy(&line));
            // libtest's `--logfile` warning has no newline: end every line
            if !line.ends_with(b"\n") {
                line.push(b'\n');
            }
            let _ = std::io::stderr().write_all(&line);
            line.clear();
        }
        w
    });
    let status = child.wait().ok();
    reg.lock().unwrap().remove(&(id.pid, id.start));
    let code = status.map(status_code).unwrap_or(1);
    let waits = reader.join().unwrap_or_default();
    let names: BTreeSet<String> = spec.names.iter().cloned().collect();
    let records = if let Some(p) = printed {
        Ok(logfile::parse_pretty(&p.join().unwrap_or_default(), &names))
    } else {
        match std::fs::read(log) {
            Ok(b) => {
                // Never infer a refusal from an exit code or a line of output, or replace any
                // actual test evidence. Only a singleton's empty log is unambiguous.
                if b.is_empty()
                    && let [name] = spec.names.as_slice()
                    && let Some(why) =
                        status.and_then(|s| test_gpu::memory_refusal(&refusal, child.id(), s))
                {
                    Ok(vec![Record {
                        name: name.clone(),
                        outcome: logfile::Outcome::Refused,
                        msg: Some(why),
                    }])
                } else {
                    logfile::parse(&String::from_utf8_lossy(&b), &names)
                }
            }
            // a process that died before it wrote any result has no logfile: every test is missing
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(e) => Err(format!("{}: {e}", log.display())),
        }
    };
    Ok(Ran {
        proc: Proc {
            unit: spec.unit.clone(),
            secs: elapsed_secs(t0.elapsed()),
            code,
            waits,
        },
        records,
    })
}

/// Sends `sig` to every registered process that is still the one registered.
pub fn signal_all(reg: &Registry, sig: i32) -> usize {
    let v: Vec<(i32, u64)> = reg.lock().unwrap().iter().copied().collect();
    v.into_iter()
        .filter(|&(pid, start)| ProcId { pid, start }.signal(sig))
        .count()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::logfile::Outcome;
    use std::os::unix::fs::PermissionsExt;

    /// A fake test executable: writes its `--exact` names (or FAKE_ALL) as `ok` records to the logfile, `failed`
    /// for names containing "bad"; exits FAKE_EXIT (default: 101 when something failed, else 0).
    pub(crate) const FAKE_TEST: &str = r#"#!/bin/bash
log=; names=()
while [ $# -gt 0 ]; do
  case "$1" in
    --logfile) log="$2"; shift 2;;
    --exact) shift;;
    *) names+=("$1"); shift;;
  esac
done
[ ${#names[@]} -gt 0 ] || names=($FAKE_ALL)
echo "waiting for GPU tests (x): held by pid 1" >&2
rc=0
for n in "${names[@]}"; do
  case "$n" in
    *ign*) echo "ignored $n" >> "$log";;
    *bad*) echo "failed $n" >> "$log"; rc=101;;
    *abort*) exit 134;;
    *) echo "ok $n" >> "$log";;
  esac
done
echo "stdout line"
exit ${FAKE_EXIT:-$rc}
"#;

    pub(crate) fn fake_test(dir: &Path) -> PathBuf {
        let p = dir.join("fake-test");
        std::fs::write(&p, FAKE_TEST).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        p
    }

    fn spec(
        prog: &Path,
        dir: &Path,
        filter: Option<&[String]>,
        names: &[&str],
        env: &[(&str, &str)],
    ) -> Spec {
        Spec {
            unit: "u".into(),
            key: "k".into(),
            program: prog.into(),
            args: exact_args(filter),
            cwd: dir.into(),
            env: Some(
                env.iter()
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .chain([("PATH".to_string(), "/usr/bin:/bin".to_string())])
                    .collect(),
            ),
            names: names.iter().map(|s| s.to_string()).collect(),
            doc: false,
        }
    }

    #[test]
    fn remote_timings_survive_the_done_checksum_round_trip() {
        let r = Ran {
            proc: Proc {
                unit: "u".into(),
                secs: elapsed_secs(std::time::Duration::new(1, 8_290_829)),
                code: 0,
                waits: Waits::default(),
            },
            records: Ok(vec![]),
        };
        let sent = [r];
        let line = serde_json::json!({"results": sent}).to_string();
        let event: serde_json::Value = serde_json::from_str(&line).unwrap();
        let got: Vec<Ran> = serde_json::from_value(event["results"].clone()).unwrap();
        assert_eq!(
            crate::remote::results_sha(&sent),
            crate::remote::results_sha(&got)
        );
    }

    #[test]
    fn a_memory_refusal_is_a_result_not_a_failed_or_missing_test() {
        let name = "run::tests::a_memory_refusal_is_a_result_not_a_failed_or_missing_test";
        const CHILD: &str = "LEO_CHECK_TEST_REFUSE_IN_CHILD";
        if let Ok(mode) = std::env::var(CHILD) {
            let log = std::env::args_os().next_back().unwrap(); // --logfile PATH
            match mode.as_str() {
                "bare" => std::process::exit(75),
                "missing" => std::fs::remove_file(log).unwrap(),
                "failed" => std::fs::write(log, format!("failed {name}\n")).unwrap(),
                "malformed" => std::fs::write(log, "failed").unwrap(),
                _ => {}
            }
            test_gpu::require_memory(1);
            unreachable!();
        }
        let d = tempfile::tempdir().unwrap();
        let launch = |mode, names: &[&str]| {
            let s = spec(
                &std::env::current_exe().unwrap(),
                d.path(),
                Some(&[name.into()]),
                names,
                &[
                    (CHILD, mode),
                    ("HOME", d.path().to_str().unwrap()),
                    (test_gpu::TIMEOUT_ENV, "0"),
                    (test_gpu::AVAILABLE_ENV, "1"),
                ],
            );
            let r = run(
                &s,
                &d.path().join("u.log"),
                true,
                &Registry::default(),
                &mut |_| {},
            )
            .unwrap();
            assert_eq!(r.proc.code, 75);
            r.records
        };
        let records = launch("refuse", &[name]).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].name, name);
        assert_eq!(records[0].outcome.word(), "refused");
        assert!(records[0].msg.is_some());
        for mode in ["bare", "missing"] {
            assert!(launch(mode, &[name]).unwrap().is_empty());
        }
        assert!(launch("refuse", &[name, "other"]).unwrap().is_empty());
        assert_eq!(
            launch("failed", &[name]).unwrap()[0].outcome,
            Outcome::Failed
        );
        assert!(launch("malformed", &[name]).is_err());
    }

    #[test]
    fn a_unit_runs_with_its_filter_and_logfile() {
        let d = tempfile::tempdir().unwrap();
        let p = fake_test(d.path());
        let reg = Registry::default();
        let filter = vec![
            "a::one".to_string(),
            "a::bad".to_string(),
            "a::ign".to_string(),
        ];
        let s = spec(
            &p,
            d.path(),
            Some(&filter),
            &["a::one", "a::bad", "a::ign"],
            &[],
        );
        let mut seen = None;
        let r = run(&s, &d.path().join("logs/u.log"), true, &reg, &mut |id| {
            seen = Some(id)
        })
        .unwrap();
        assert!(seen.is_some() && reg.lock().unwrap().is_empty());
        assert_eq!(r.proc.code, 101);
        assert_eq!(r.proc.waits.lock(), "<60");
        let rec = r.records.unwrap();
        let got: Vec<_> = rec.iter().map(|r| (r.name.as_str(), r.outcome)).collect();
        assert_eq!(
            got,
            [
                ("a::one", Outcome::Ok),
                ("a::bad", Outcome::Failed),
                ("a::ign", Outcome::Ignored)
            ]
        );
        // the whole executable, with its environment
        let s = spec(&p, d.path(), None, &["x", "y"], &[("FAKE_ALL", "x y")]);
        let r = run(&s, &d.path().join("logs/w.log"), false, &reg, &mut |_| {}).unwrap();
        assert_eq!((r.proc.code, r.records.unwrap().len()), (0, 2));
        // an abort before any record: nothing parsed, all missing
        let s = spec(&p, d.path(), Some(&["abort".to_string()]), &["abort"], &[]);
        let r = run(&s, &d.path().join("logs/a.log"), true, &reg, &mut |_| {}).unwrap();
        assert_eq!((r.proc.code, r.records.unwrap().len()), (134, 0));
    }
}
