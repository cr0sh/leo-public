//! Shared timed lock for focused preparation, never for admission.

use leo_lock::{Gate, Layout, LeaseFd, Mode};
use leo_paths::Paths;

/// Call before the status probe. A lease marker defers to `super::gate`, which must verify
/// the enclosing grant before any work; never take timed after its GPU. Only a `Some` guard
/// permits preparation for a new grant. Drop it before queueing; `LeaseFd` is close-on-exec.
pub(super) fn enter(paths: &Paths) -> Result<Option<LeaseFd>, String> {
    if std::env::var_os(leo_lock::LEASE_ENV).is_some() {
        return Ok(None);
    }
    prepare(
        paths,
        Layout::new(paths.state_dir()).gate(),
        std::env::var(leo_lock::TIMED_LOCK_ENV).is_ok_and(|v| v == leo_lock::TIMED_LOCK_HELD),
        || leo_paths::host::signal_pending() != 0,
    )
}

fn prepare(
    paths: &Paths,
    gate: Gate,
    marked: bool,
    mut stop: impl FnMut() -> bool,
) -> Result<Option<LeaseFd>, String> {
    match gate {
        Gate::NoEpoch => return Ok(None),
        Gate::Refused(why) => return Err(why),
        Gate::Scoped => {}
    }
    if marked {
        return Err("parent holds timed.lock without a lease; even a shared hold can deadlock with a queued \
                    timed-exclusive request. Release it around the focused call.".into());
    }
    let lock = paths.timed_lock();
    let gate = lock.with_added_extension("gate");
    let shared =
        |path: &std::path::Path| LeaseFd::try_lock(path, Mode::Shared).map_err(|e| e.to_string());
    let started = std::time::Instant::now();
    let mut next_notice = 0;
    let mut holders = leo_lock::TimedWaitNote::default();
    loop {
        if stop() {
            return Err("interrupted while waiting for the timed lock".into());
        }
        if let Some(_gate) = shared(&gate)?
            && let Some(guard) = shared(&lock)?
        {
            return Ok(Some(guard));
        }
        let elapsed = started.elapsed().as_secs();
        if elapsed >= next_notice {
            let still = if next_notice == 0 { "" } else { "still " };
            eprintln!(
                "gpu-test: {still}waiting for a queued or running timed-exclusive request ({}; {elapsed} s so far)",
                lock.display()
            );
            next_notice = elapsed + 60;
        }
        holders.poll(&lock, |line| eprintln!("gpu-test: {line}"));
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};
    use tempfile::{TempDir, tempdir};

    fn state() -> (TempDir, Paths) {
        let dir = tempdir().unwrap();
        let paths = Paths::from_lookup(|k| (k == "HOME").then(|| dir.path().into())).unwrap();
        (dir, paths)
    }

    // In parallel libtest a concurrent fork can keep a copy briefly, until exec.
    fn assert_released(path: &std::path::Path) {
        let deadline = Instant::now() + Duration::from_secs(1);
        while LeaseFd::try_lock(path, Mode::Exclusive).unwrap().is_none() {
            assert!(Instant::now() < deadline, "still held: {}", path.display());
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn no_epoch_needs_nothing_but_unknown_state_and_inherited_holds_refuse() {
        let (_dir, paths) = state();
        assert!(enter(&paths).unwrap().is_none());
        assert!(!paths.state_dir().exists());
        let layout = Layout::new(paths.state_dir());
        std::fs::create_dir_all(layout.lease_dir()).unwrap();
        assert!(prepare(&paths, layout.gate(), false, || false).is_err());
        assert!(prepare(&paths, Gate::Scoped, true, || false).is_err());
        assert!(!paths.timed_lock().exists());
    }

    #[test]
    fn shared_until_drop_without_keeping_the_gate() {
        let (_dir, paths) = state();
        let guard = prepare(&paths, Gate::Scoped, false, || false).unwrap();
        let lock = paths.timed_lock();
        let gate = paths.state_dir().join("timed.lock.gate");
        assert_released(&gate);
        assert!(LeaseFd::try_lock(&lock, Mode::Shared).unwrap().is_some());
        assert!(LeaseFd::try_lock(&lock, Mode::Exclusive).unwrap().is_none());
        drop(guard);
        assert_released(&lock);
    }

    #[test]
    fn waits_for_a_waiting_then_running_exclusive_lease() {
        let (_dir, paths) = state();
        let lock = paths.timed_lock();
        let mut gate =
            LeaseFd::try_lock(&paths.state_dir().join("timed.lock.gate"), Mode::Exclusive).unwrap();
        let mut timed = None;
        // The stop check at each poll is our barrier. On the first poll only the gate
        // is busy. Grant before the second; release before the third.
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut poll = 0;
        let guard = prepare(&paths, Gate::Scoped, false, || {
            poll += 1;
            match poll {
                1 => assert!(gate.is_some()),
                2 => {
                    timed = LeaseFd::try_lock(&lock, Mode::Exclusive).unwrap();
                    assert!(timed.is_some());
                    drop(gate.take());
                }
                3 => drop(timed.take()),
                _ => assert!(Instant::now() < deadline, "did not enter after release"),
            }
            false
        })
        .unwrap();
        assert!(poll >= 3);
        assert!(guard.is_some());
    }

    #[test]
    fn interrupted_wait_releases_the_gate() {
        let (_dir, paths) = state();
        let lock = paths.timed_lock();
        let _held = LeaseFd::try_lock(&lock, Mode::Exclusive).unwrap().unwrap();
        let mut poll = 0;
        let result = prepare(&paths, Gate::Scoped, false, || {
            poll += 1;
            poll > 1
        });
        assert!(result.is_err());
        assert_eq!(poll, 2);
        assert_released(&paths.state_dir().join("timed.lock.gate"));
    }
}
