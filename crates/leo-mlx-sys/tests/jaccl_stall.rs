//! CPU only. Isolate the fake verbs and the real `_exit` in a bounded child.
use leo_mlx_sys as _;
use std::ffi::{CString, c_char};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

unsafe extern "C" {
    fn jaccl_stall_test(scenario: *const c_char);
}

#[test]
fn mesh_progress() {
    const CASE: &str = "LEO_TEST_JACCL_SCENARIO";
    if let Ok(case) = std::env::var(CASE) {
        let name = CString::new(case).unwrap();
        // SAFETY: name lives through the call; no other test shares this process.
        unsafe { jaccl_stall_test(name.as_ptr()) };
        return;
    }

    const TIMEOUT: &str = "no progress for 60000 ms";
    for (case, reason, count) in [
        ("sum", TIMEOUT, 1),
        ("gather", TIMEOUT, 1),
        ("midway", TIMEOUT, 13),
        ("slow", "", 0),
        ("wires", "", 0),
        ("idle", "", 0),
        ("both", TIMEOUT, 9),
        ("qp", "Queue pair is in error state", 1),
        ("flush", "Work completion failed with status", 1),
        ("cq", "Polling the completion queue failed", 1),
    ] {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "mesh_progress"])
            .env(CASE, case)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while child.try_wait().unwrap().is_none() {
            if Instant::now() >= deadline {
                let _ = child.kill();
                child.wait().unwrap();
                panic!("{case}: stalled child");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let output = child.wait_with_output().unwrap();
        let log = String::from_utf8(output.stderr).unwrap();
        if reason.is_empty() {
            assert!(output.status.success(), "{case}: {log}");
            continue;
        }
        assert_eq!(output.status.code(), Some(6), "{case}: {log}");
        assert_eq!(log.lines().count(), 1, "{case}: {log}");
        assert!(
            log.starts_with(&format!("[jaccl] fatal: {reason}")),
            "{case}: {log}"
        );
        let op = if case == "gather" {
            "all_gather"
        } else {
            "all_sum"
        };
        let wire = usize::from(case == "both" && log.contains("wire=1"));
        let qp = 42 + wire;
        assert!(
            log.ends_with(&format!(
                "; op={op} bytes=1048576 wire={wire} peer=1 qp={qp} completions={count}\n"
            )),
            "{case}: {log}"
        );
    }
}
