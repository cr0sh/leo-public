//! Process and GPU memory readings for `resources` rows (macOS).

/// (physical footprint, resident size) of this process in bytes (proc_pid_rusage RUSAGE_INFO_V2); None on error.
pub fn footprint() -> Option<(u64, u64)> {
    // SAFETY: rusage_info_v2 is plain data that proc_pid_rusage fills for the RUSAGE_INFO_V2 flavor.
    unsafe {
        let mut ri: libc::rusage_info_v2 = std::mem::zeroed();
        let rc = libc::proc_pid_rusage(
            std::process::id() as libc::c_int,
            libc::RUSAGE_INFO_V2,
            (&mut ri as *mut libc::rusage_info_v2).cast(),
        );
        (rc == 0).then_some((ri.ri_phys_footprint, ri.ri_resident_size))
    }
}

/// The GPU's "In use system memory" in bytes (IOAccelerator's PerformanceStatistics, read with `ioreg`, about
/// 10–30 ms: call it off the hot path). None when the key or `ioreg` is missing.
pub fn iogpu_in_use() -> Option<u64> {
    let out = std::process::Command::new("/usr/sbin/ioreg")
        .args(["-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    parse_in_use(&String::from_utf8_lossy(&out.stdout))
}

/// `"In use system memory"=N` from ioreg's output (not the `(driver)` variant); the sum over accelerators.
fn parse_in_use(text: &str) -> Option<u64> {
    const KEY: &str = "\"In use system memory\"=";
    let mut sum = None;
    for (i, _) in text.match_indices(KEY) {
        let digits: String = text[i + KEY.len()..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        if let Ok(n) = digits.parse::<u64>() {
            sum = Some(sum.unwrap_or(0) + n);
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footprint_reads() {
        let (fp, rss) = footprint().unwrap();
        assert!(fp > 0 && rss > 0);
    }

    #[test]
    fn parses_in_use_not_driver() {
        let t = r#"| "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=204473286656,"In use system memory"=193629388800}"#;
        assert_eq!(parse_in_use(t), Some(193_629_388_800));
        assert_eq!(parse_in_use("nothing"), None);
    }
}
