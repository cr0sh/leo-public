//! Focused placement uses the same samples and candidate order for real runs and workspace preflight.

use super::*;

// The largest declaration a focused run can reach today. This is a preference between
// usable hosts, not an entry requirement: tests check actual peaks and fixture loads.
const PREFERRED_PEAK: u64 = 23_000_000_000;

// What a focused test must find at its turn: the floor plus its declared peak. Not
// `leo_lock::test_gpu::needed_alone`, which is the routine check's rule for its slots.
fn turn_need(peak: u64) -> u64 {
    leo_lock::test_gpu::FLOOR_BYTES.saturating_add(peak)
}

#[derive(Clone, Debug)]
pub(super) struct Sample {
    pub name: String,
    pub bytes: Option<u64>,
    pub reasons: Vec<String>,
    // A pin or headroom preference narrows the offer, not eligibility.
    omitted: Option<String>,
}

impl Sample {
    pub fn new(name: &str, bytes: Option<u64>) -> Self {
        Self {
            name: name.into(),
            bytes,
            reasons: Vec::new(),
            omitted: None,
        }
    }
    pub fn record<T>(&mut self, result: Result<T, String>) -> Option<T> {
        match result {
            Ok(v) => Some(v),
            Err(e) => {
                self.reasons.push(e);
                None
            }
        }
    }
    pub fn eligible(&self) -> bool {
        self.reasons.is_empty()
    }
    pub fn candidate(&self) -> bool {
        self.eligible() && self.omitted.is_none()
    }
    fn exclusions(&self) -> Vec<&str> {
        self.reasons
            .iter()
            .chain(&self.omitted)
            .map(String::as_str)
            .collect()
    }
    pub fn reading(&self) -> String {
        let amount = self.bytes.map_or_else(|| "unknown".into(), gb);
        format!("{}: {amount} available", self.name)
    }
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

pub(super) struct Placement {
    pub peer: Sample,
    pub local: Sample,
    notice: Option<String>,
}

impl Placement {
    pub fn choose(peer: &Sample, local: &Sample, pin: Option<&str>) -> Self {
        let mut peer = peer.clone();
        let mut local = local.clone();
        let floor = turn_need(0);
        for h in [&mut peer, &mut local] {
            match h.bytes {
                Some(n) if n < floor => {
                    h.reasons
                        .push(format!("{} below the {} floor", gb(n), gb(floor)))
                }
                None if h.eligible() => h.reasons.push("available memory unknown".into()),
                _ => (),
            }
        }
        let mut notice = None;
        if let Some(name) = pin {
            for other in [&mut peer, &mut local]
                .into_iter()
                .filter(|h| h.name != name)
            {
                let mut line = format!("gpu-test: --host {name} pinned this run");
                if other.eligible() {
                    line += &format!(
                        "; {} was also eligible at preflight (pin only for inputs that exist on one host)",
                        other.name
                    );
                }
                notice = Some(line);
                other.omitted = Some(format!("pinned to {name} by --host"));
            }
        } else if peer.eligible() && local.eligible() {
            let (lower, higher) = if peer.bytes < local.bytes {
                (&mut peer, &local)
            } else {
                (&mut local, &peer)
            };
            let best = higher.bytes.unwrap();
            let threshold = turn_need(PREFERRED_PEAK).min(best);
            if let Some(n) = lower.bytes
                && n < threshold
            {
                lower.omitted = Some(format!(
                    "below the {} headroom preference ({} available; {} has {})",
                    gb(threshold),
                    gb(n),
                    higher.name,
                    gb(best)
                ));
            }
        }
        Self {
            peer,
            local,
            notice,
        }
    }
    pub fn candidates(&self) -> Vec<String> {
        [&self.peer, &self.local]
            .into_iter()
            .filter(|h| h.candidate())
            .map(|h| h.name.clone())
            .collect()
    }
    pub fn preflight(&self) -> crate::report::Report {
        let mut report = crate::report::Report::default();
        for h in [&self.peer, &self.local] {
            report.push(format!("gpu-test: preflight {}", h.reading()));
            if !h.candidate() {
                let kind = if h.eligible() {
                    "a candidate"
                } else {
                    "eligible"
                };
                report.push(format!(
                    "gpu-test: {} not {kind}: {}",
                    h.name,
                    h.exclusions().join("; ")
                ));
            }
        }
        if let Some(line) = &self.notice {
            report.push(line);
        }
        report
    }
    pub fn other(&self, host: &str) -> &Sample {
        if host == self.local.name {
            &self.peer
        } else {
            &self.local
        }
    }
    pub fn placed(&self, host: &str, waited: f64) -> String {
        let other = self.other(host);
        let why = if other.candidate() {
            String::new()
        } else {
            format!(
                "{} excluded: {}; ",
                other.name,
                other.exclusions().join("; ")
            )
        };
        format!(
            "gpu-test: placed on {host} (one of {}; {why}waited {waited:.1} s for admission)",
            self.candidates().join(", ")
        )
    }
}

pub(super) fn roots(args: &[String]) -> Result<&[String], String> {
    let dirs = &args[1..];
    if dirs.is_empty() || dirs.iter().any(|d| d.is_empty() || d.starts_with('-')) {
        return Err("--eligibility needs one or more workspace directories and no options".into());
    }
    Ok(dirs)
}

pub(super) fn explain(dirs: &[String]) -> i32 {
    match census(dirs) {
        Ok(()) => 0,
        Err(why) => {
            eprintln!("gpu-test: eligibility unavailable: {why}");
            interrupted("checking eligibility").unwrap_or(dispatch::EXIT_CLOSED)
        }
    }
}

fn path_matches(record: &Install) -> bool {
    let path = std::env::var_os("PATH").unwrap_or_default();
    let found = dispatch::which("leoctl", &path).and_then(|p| p.canonicalize().ok());
    found.is_some()
        && found
            == record
                .file(leo_paths::install::LEO)
                .path
                .canonicalize()
                .ok()
}

/// The inspected worktrees supply data, never commands. No lock, work directory, helper
/// installation or hash save; the only remote calls are a probe and read-only inventories.
fn census(dirs: &[String]) -> Result<(), String> {
    let paths = leo_paths::Paths::from_env().map_err(|e| e.to_string())?;
    let cfg = match probe_gate(&paths, None) {
        Gate::Admit(cfg) => cfg,
        Gate::Pass(why) => return Err(format!("no new admission ({why})")),
        Gate::Closed(why) => return Err(why),
    };
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut hashes = HashCache::open(Some(paths.cache_dir().join("check/hashes.json")));
    let sha = hashes.sha256(&me).map_err(|e| e.to_string())?;
    let local = Sample::new(&cfg.lock_host, Some(crate::remote::available_bytes()));
    let (host, mut common) = peer_host(&cfg);
    let record = common.record(read_install(&paths));
    let matches = record.as_ref().is_some_and(path_matches);
    let verified = record.as_ref().is_some_and(|r| {
        common
            .record(verdict(dispatch::recorded_install_verdict(r, &mut hashes)))
            .is_some()
    });
    let peer = host
        .zip(record.as_ref())
        .and_then(|(h, r)| common.record(probe_peer(h, &sha, r)));
    let mut inventories = BTreeMap::new();
    let mut eligible = 0;
    eprintln!(
        "gpu-test: workspace preflight only; binary audit, capture races and test overrides not evaluated"
    );
    for dir in dirs {
        if signal_pending() != 0 {
            return Err("interrupted".into());
        }
        let ws = Path::new(dir)
            .canonicalize()
            .map_err(|e| format!("{dir}: {e}"))?;
        if !ws.join(".git").exists() {
            return Err(format!("{} is not a worktree root", ws.display()));
        }
        let mut there = common.clone();
        let stats = there.record(stage::census(&ws, &mut hashes));
        let local_fx = stage::fixtures(&ws, paths.data_dir(), &mut hashes);
        let local_state = local_fx
            .as_ref()
            .err()
            .cloned()
            .unwrap_or_else(|| "verified".into());
        let mut peer_state = "unknown".to_string();
        let fixtures = there.record(local_fx).unwrap_or_default();
        if let Some(peer) = &peer {
            let key: Vec<_> = fixtures
                .iter()
                .map(|f| (f.rel.clone(), f.id.clone()))
                .collect();
            let ready = dispatch::Ready::Explain;
            let result = inventories
                .entry(key)
                .or_insert_with(|| ready.inspect(peer, &me, &sha, &ws, &fixtures));
            match result {
                Ok(inv) => {
                    there.bytes = Some(inv.available_bytes);
                    let checked = verdict(dispatch::check_inventory(peer, &fixtures, inv, ready));
                    if local_state == "verified" {
                        peer_state = checked
                            .as_ref()
                            .err()
                            .cloned()
                            .unwrap_or_else(|| "verified".into());
                    }
                    there.record(checked);
                }
                Err(e) => there.reasons.push(e.clone()),
            }
        }
        let untracked = stats.as_ref().map(|s| s.untracked);
        if let Some(problem) = stats.as_ref().and_then(|s| s.problem.as_ref()) {
            there.reasons.push(problem.clone());
        }
        let decision = Placement::choose(&there, &local, None);
        let candidates = decision.candidates();
        eligible += usize::from(decision.peer.eligible());
        for (sample, state) in [(&decision.peer, peer_state), (&decision.local, local_state)] {
            println!(
                "{}",
                serde_json::json!({
                    "path": ws, "host": sample.name,
                    "tracked_count": stats.as_ref().map(|s|s.tracked), "untracked_count": untracked,
                    "untracked_bytes": stats.as_ref().map(|s|s.untracked_bytes),
                    "tree_error": stats.as_ref().and_then(|s| s.problem.as_ref()),
                    "path_matches_install": matches, "install_verified": verified,
                    "fixtures": state, "available_bytes": sample.bytes,
                    "verdict": if sample.eligible() { "eligible" } else { "excluded" },
                    "reasons": sample.exclusions(), "candidates": candidates,
                })
            );
        }
    }
    eprintln!(
        "gpu-test: {} worktrees; peer eligible at preflight: {eligible}",
        dirs.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn headroom_narrows_the_offer_not_eligibility() {
        let decision = Placement::choose(&sample("host-a", 60), &sample("host-b", 46), None);
        assert!(decision.local.eligible());
        assert_eq!(decision.candidates(), ["host-a"]);
        let text = decision.preflight().text();
        assert!(text.contains("host-b not a candidate: below the 47.0 GB headroom preference (46.0 GB available; host-a has 60.0 GB)"),"{text}");
    }

    fn sample(name: &str, gb: u64) -> Sample {
        Sample::new(name, Some(gb * 1_000_000_000))
    }

    #[test]
    fn prefer_the_peer_unless_only_one_host_has_headroom() {
        let both = &["host-a", "host-b"][..];
        for (peer, local, pin, want) in [
            (68, 55, None, both),
            (55, 68, None, both),
            (47, 47, None, both),
            (47, 55, None, both),
            (55, 47, None, both),
            (46, 47, None, &["host-b"]),
            (47, 46, None, &["host-a"]),
            (25, 25, None, both),
            (23, 24, None, &["host-b"]),
            (24, 23, None, &["host-a"]),
            (23, 23, None, &[]),
            (25, 55, Some("host-a"), &["host-a"]),
            (55, 25, Some("host-b"), &["host-b"]),
            (23, 55, Some("host-a"), &[]),
            (55, 23, Some("host-b"), &[]),
        ] {
            let decision =
                Placement::choose(&sample("host-a", peer), &sample("host-b", local), pin);
            assert_eq!(
                decision.candidates(),
                want,
                "peer {peer}, local {local}, {pin:?}"
            );
        }
    }

    #[test]
    fn a_drop_or_error_during_staging_restores_the_local_alternative() {
        let local = sample("host-b", 40);
        let mut peer = sample("host-a", 68);
        let candidates = |p: &Sample| Placement::choose(p, &local, None).candidates();
        assert_eq!(candidates(&peer), ["host-a"]);
        peer.bytes = Some(0);
        assert_eq!(candidates(&peer), ["host-b"]);
        peer.bytes = Some(68_000_000_000);
        peer.reasons.push("staging failed".into());
        assert_eq!(candidates(&peer), ["host-b"]);
        assert!(
            Placement::choose(&peer, &local, Some("host-a"))
                .candidates()
                .is_empty()
        );
    }

    #[test]
    fn pin_notice_is_about_preflight_not_successful_staging() {
        let local = sample("host-b", 55);
        let peer = sample("host-a", 68);
        let pinned = |p| Placement::choose(p, &local, Some("host-b"));
        let line = pinned(&peer).notice.unwrap();
        assert!(
            line.contains("--host host-b pinned this run; host-a was also eligible at preflight")
        );
        assert!(
            !pinned(&sample("host-a", 2))
                .notice
                .unwrap()
                .contains("also eligible")
        );
    }

    #[test]
    fn singleton_report_explains_the_other_host() {
        let mut peer = sample("host-a", 10);
        peer.reasons.push("install mismatch".into());
        let decision = Placement::choose(&peer, &sample("host-b", 55), None);
        let line = decision.placed("host-b", 0.25);
        assert!(
            line.contains("host-a") && line.contains("install mismatch") && line.contains("floor"),
            "{line}"
        );
    }

    #[test]
    fn eligibility_requires_only_workspace_arguments() {
        let args = |s: &[&str]| s.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            roots(&args(&["--eligibility", "a", "b"])).unwrap(),
            ["a", "b"]
        );
        for case in [
            &["--eligibility"][..],
            &["--eligibility", "--host", "a"],
            &["--eligibility", "a", "-p", "b"],
            &["--eligibility", ""],
        ] {
            assert!(roots(&args(case)).is_err());
        }
    }
}
