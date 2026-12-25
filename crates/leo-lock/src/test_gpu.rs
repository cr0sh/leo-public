//! A GPU test process's hold on the GPU test lock, and the memory floor in front of each GPU test.
//!
//! A test process takes `gpu.lock` (or, under a verified lease, its nested `<path>.run`) at
//! its first GPU test and keeps it until it exits, not per test: a process keeps its MLX buffer cache and loaded
//! fixtures between tests, so two processes that took turns test by test still had both resident (the machine's
//! wired memory ran out on 2026-12-10). Within the process a mutex lets one test at a time in, as the per-test lock
//! did. A second process, from another worktree's check or a hand-run `cargo test`, waits for the first to exit.
//!
//! - Waiting prints `waiting for GPU tests (<path>): held by pid N exe` once to stderr (not through libtest's
//!   capture), then `still waiting ...` every minute, and gives up after [`TIMEOUT_ENV`] seconds (default one
//!   hour) with a panic that names the holder.
//! - Each test declares the memory it needs at its peak ([`ProcessLock::enter`]'s `peak`; 0 for a small one). It starts
//!   only when `peak + FLOOR_BYTES` are available (`mem::live_available_bytes`), and a fixture loads only when its
//!   bytes fit the same way ([`require_memory`]). Each is one reading, never a wait. A failed reading fails the test.
//!   [`AVAILABLE_ENV`] replaces the measured availability (a test hook: it lets a test simulate low memory).
//!
//! A process waits for the lock, never for memory: by then it is under the lock (its own, its lease's or its
//! parent's), and whoever has the memory may need that lock first. A resident weight segment, say, is kept for runs
//! that attach it, and they queue behind this process. So a process short of memory gives up at once
//! ([`refuse_memory`]): it says what is missing and who has it and exits with [`REFUSED`], which releases the lock.
//! Its test did not run, nor do the others left in the process; that is not a test failure. A launcher tells the two
//! apart with [`REFUSAL_ENV`] and [`memory_refusal`], never by the exit status alone; `cargo test` reports an abnormal
//! exit of the whole binary, with the reason on stderr before it. Fixtures that earlier tests left in the process
//! count as used memory, so a test refused there may still fit in a process of its own.
//!
//! - Under a lease (`LEO_LEASE` set) the process nests only when its descriptors hold the GPU lock its test takes
//!   ([`crate::authority::lease_gpu`]): it takes `<path>.run` then; otherwise it fails at once, saying why, instead
//!   of waiting for the lock its own lease (or no lease) holds.
//!
//! The routine nextest check is the sole exception to one GPU test process at a time. [`run_check`]
//! takes the same lock once (including lease proof and nesting), chooses one to three slots from the
//! memory available at that moment, then passes its locked descriptor through nextest. Each test
//! proves the descriptor's identity and exclusive flock on the expected path. Neither the
//! environment nor a nextest group grants permission. A test using a different state directory
//! still takes its own lock normally.
//!
//! The run waits for nothing that anyone must release: it holds this lock, and the whole check holds the
//! timed-run lock shared, so whoever has the memory (a resident weight segment, say) may be unable to finish
//! with it until the check ends. Short of memory, the start of the run and of each test only give the cached fixtures
//! back to the kernel's inactive list ([`crate::give_back`]) and let the last test's memory come back, for at most
//! [`SETTLE`]. Then the run fails, or the test is refused and the run stops there, since it can no longer pass. A
//! fixture load has one reading and gives nothing back: the pages may be the test's own.
//!
//! Under that hold the ledger is one flock per slot beside the lock. Each represents 32 decimal GB;
//! reserve at least one, rounding peaks up, including later fixture declarations. A test that needs
//! more slots than the run has takes all of them, so it runs alone. A test starts only with every slot of the run
//! available above the floor ([`needed`]), whatever it declares: the tests beside it may hold their slots without
//! having taken the memory yet. So the test that starts last counts them all, and together they stay above the floor
//! as long as each stays within its slots. That start counts nothing its own process already holds, so a process gets
//! one turn there: a second one fails, whatever is available ([`SECOND_TURN`]). No stale rows: the kernel releases each reservation on process exit, even
//! SIGKILL. Only holders can use this ledger and the next run can't start until the last inherited descriptor closes.
//! The scheduler should leave enough slots free; a test never waits for one. (A child process that a test launches
//! under its own reservation has no turn: short of memory it exits as outside the check, and its test passes the
//! refusal on with [`refuse_memory`].)
//!
//! The one thing test processes of a run do wait for is the gate `gpu.lock.metal`, one process at a time through its
//! first launch ([`init_context`]). The wait is bounded ([`GATE_WAIT`]), names the holder when it fails, and is
//! recorded ([`GATE_WAITS_ENV`]), because it is not the waiting test's own time.
//!
//! Lock order: timed lock, then GPU lock.

use crate::gpu::{
    GpuGuard, gpu_lock_holder, gpu_lock_path, held_by_acquire, holder_name, try_flock,
};
use crate::mem::live_available_bytes;
use std::fs::File;
use std::io::Write;
use std::os::fd::RawFd;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::sleep;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The memory that must stay available on top of a test's declared peak (24 GB, whatever floor the server is set to).
pub const FLOOR_BYTES: u64 = 24_000_000_000;
/// Seconds a test process waits for the lock before it fails (default [`DEFAULT_TIMEOUT`]).
pub const TIMEOUT_ENV: &str = "LEO_GPU_LOCK_TIMEOUT";
/// A test hook: the available bytes the floor sees instead of the measured ones.
pub const AVAILABLE_ENV: &str = "LEO_TEST_MEM_AVAILABLE_BYTES";
/// Where a launcher wants a refusal for memory recorded: a path of its own for each process it starts, with no file
/// there yet. Read it with [`memory_refusal`].
pub const REFUSAL_ENV: &str = "LEO_CHECK_MEMORY_REFUSAL";
/// The exit status of a test process refused for memory.
pub const REFUSED: i32 = 75;
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(3600);
/// How often a waiting process says so again.
const BEAT: Duration = Duration::from_secs(60);
const LOCK_POLL: Duration = Duration::from_millis(100);

/// What [`ProcessLock::enter`] needs to know; [`process_settings`] reads it from the environment.
pub struct Settings<'a> {
    /// The machine lock (`gpu.lock`).
    pub path: PathBuf,
    pub timeout: Duration,
    /// How long a run's start or a test's start under it may take to find enough memory ([`SETTLE`]).
    pub settle: Duration,
    /// How often a wait repeats its message.
    pub beat: Duration,
    /// The slots of the routine check's run ([`SLOTS_ENV`]); read only under its proven hold.
    pub slots: u64,
    /// The bytes available now; an error fails the test, or the run's start.
    pub available: &'a (dyn Fn() -> std::io::Result<u64> + Sync),
    /// Gives the cached fixtures back to the kernel's inactive list, so that they count as available.
    pub give_back: &'a (dyn Fn() + Sync),
    /// The end of the routine check's run, after its command's exit and before the lock is free
    /// ([`crate::give_back::at_run_end`]). It cannot change the run's result.
    pub run_end: &'a (dyn Fn() + Sync),
    /// Where the messages go.
    pub note: &'a (dyn Fn(&str) + Sync),
}

/// One process's hold on the GPU test lock (a `static` in a test process; see the module doc).
pub struct ProcessLock {
    run: Mutex<()>,
    /// The machine lock, taken at the first `enter` and kept until the process exits (or this value is dropped); the
    /// failure of that take is kept too, so later tests fail at once instead of waiting out the timeout again.
    held: OnceLock<Result<Hold, String>>,
}

impl Default for ProcessLock {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcessLock {
    pub const fn new() -> Self {
        ProcessLock {
            run: Mutex::new(()),
            held: OnceLock::new(),
        }
    }

    /// Lets one test in: takes the machine lock if this process has not (waiting for its holder) and waits for the
    /// process's other tests, then checks that the memory it needs is available. The guard is the test's turn.
    pub fn enter(&self, s: &Settings, peak: u64) -> Result<MutexGuard<'_, ()>, String> {
        let (turn, hold) = self.turn(s)?;
        hold.check_memory(s, peak, false)?;
        Ok(turn)
    }

    /// [`ProcessLock::enter`] without its memory check: every error is about the lock.
    fn turn(&self, s: &Settings) -> Result<(MutexGuard<'_, ()>, &Hold), String> {
        // a test that panicked while holding its turn poisoned nothing worth keeping
        let turn = self.run.lock().unwrap_or_else(PoisonError::into_inner);
        let hold = self
            .held
            .get_or_init(|| take(s))
            .as_ref()
            .map_err(Clone::clone)?;
        Ok((turn, hold))
    }
}

const CHECK_FD: &str = "LEO_GPU_LOCK_FD";
/// The slots [`run_check`] chose, for its command. It can only lower [`SLOTS`]; it grants nothing.
const SLOTS_ENV: &str = "LEO_GPU_SLOTS";
/// One GPU test's share of a run. The largest take is 29.7 GB, from parts measured on 2026-12-23: 7.9 GB private, the
/// reduced model and the test draft (21.5 GB) and the test's own executable. The largest fall seen was 29.3 GB.
pub const SLOT: u64 = 32_000_000_000;
/// Why the routine check refuses a process its second turn.
const SECOND_TURN: &str = "a second GPU turn in one process: the routine check admits a process once, and what it kept \
     from its first turn would count against the second. Split the test, or hold one turn around all of it";
/// The most slots a run has.
const SLOTS: u64 = 3;
/// Added once to what a test or a run needs to start: the counts of a reading are not from the same instant, and other
/// processes grow a little while the tests run.
const MARGIN: u64 = 1_000_000_000;
/// The most time a start spends short of memory. The last test's memory is back within about 0.2 s of its exit.
const SETTLE: Duration = Duration::from_secs(1);
const SETTLE_POLL: Duration = Duration::from_millis(20);

/// What must be available to start a test that runs alone on its host: its declared peak (0 when it declares none),
/// at least a whole slot, above the floor.
pub const fn needed_alone(peak: u64) -> u64 {
    let take = if peak > SLOT { peak } else { SLOT };
    (FLOOR_BYTES + MARGIN).saturating_add(take)
}

/// The same with `slots` slots in use: this test's and those of the tests beside it.
fn needed(slots: u64, peak: u64) -> u64 {
    needed_alone(peak.max(slots * SLOT))
}

fn read(s: &Settings) -> Result<u64, String> {
    (s.available)().map_err(|e| format!("cannot read the available memory: {e}"))
}

/// The first and the last reading of the available memory. While it is below `need`, gives the cached fixtures back
/// and reads again, until `s.settle` has passed. Silent: a test's output decides whether its timeout is retried
/// (tools/nextest-report.py).
fn settled(s: &Settings, need: u64) -> Result<(u64, u64), String> {
    let first = read(s)?;
    let (start, mut last) = (Instant::now(), first);
    while last < need && start.elapsed() < s.settle {
        (s.give_back)();
        sleep(SETTLE_POLL);
        last = read(s)?;
    }
    Ok((first, last))
}

enum Hold {
    Serial { _guard: GpuGuard },
    Check(Mutex<Reservation>),
}

#[derive(Default)]
struct Reservation {
    /// The process has had its turn.
    entered: bool,
    slots: Vec<File>,
    peak: u64,
    fixtures: u64,
}

impl Hold {
    fn check_memory(&self, s: &Settings, bytes: u64, fixture: bool) -> Result<(), String> {
        let Self::Check(lock) = self else {
            return serial_memory(s, read(s)?, bytes);
        };
        let mut r = lock.lock().unwrap_or_else(PoisonError::into_inner);
        if fixture {
            r.fixtures = r.fixtures.saturating_add(bytes);
        } else {
            if r.entered {
                return Err(SECOND_TURN.into());
            }
            r.peak = r.peak.max(bytes);
        }
        let slots = r.peak.saturating_add(r.fixtures).div_ceil(SLOT).max(1);
        if slots > SLOTS {
            return Err(format!(
                "GPU memory budget exceeded ({slots} slots needed, a run has at most {SLOTS})"
            ));
        }
        let reserve = slots.min(s.slots);
        // Never block or drop an existing slot. Partial reservations are conservative
        // and disappear with the failed process, just like completed ones.
        for i in 0..s.slots {
            if r.slots.len() as u64 >= reserve {
                break;
            }
            let path = s.path.with_extension(format!("lock.slot{i}"));
            let f = crate::gpu::open(&path).map_err(|e| e.to_string())?;
            if try_flock(&f, &path).map_err(|e| e.to_string())? {
                r.slots.push(f);
            }
        }
        if (r.slots.len() as u64) < reserve {
            return Err(format!(
                "GPU memory budget exceeded ({reserve} slots needed, {} in this run); add threads-required for this test in .config/nextest.toml",
                s.slots
            ));
        }
        let (need, (first, available)) = if fixture {
            let now = read(s)?;
            (FLOOR_BYTES.saturating_add(bytes), (now, now))
        } else {
            let need = needed(s.slots, bytes);
            (need, settled(s, need)?)
        };
        if available < need {
            return Err(stop_check(
                s,
                &format!(
                    "{available} bytes available ({first} at the first reading), needs {need} including floor; {}",
                    memory_holder(s)
                ),
            ));
        }
        r.entered |= !fixture;
        Ok(())
    }
}

/// Where a test refused for memory says so to [`run_check`].
fn short_path(lock: &std::path::Path) -> PathBuf {
    lock.with_extension("lock.short")
}

/// Tells the routine check's holder, which stops the run, that a test was refused for memory. Returns the message to
/// fail the test with (tools/nextest-report.py knows its first words); it fails whether or not the file is written.
fn stop_check(s: &Settings, why: &str) -> String {
    let why = format!("memory short (another process), not a slow test: {why}");
    let _ = std::fs::write(short_path(&s.path), &why);
    why
}

fn holder(fd: RawFd, path: &std::path::Path) -> Result<bool, String> {
    let id =
        crate::authority::fd_identity(fd).ok_or_else(|| format!("{CHECK_FD}={fd} is not open"))?;
    match crate::identity::Identity::at(path) {
        Ok(at) if at == id => {}
        Ok(_) => return Ok(false),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.to_string()),
    }
    if !crate::authority::holds_exclusive(fd, path).map_err(|e| e.to_string())? {
        return Err(format!(
            "{CHECK_FD}={fd} does not hold {} exclusively",
            path.display()
        ));
    }
    Ok(true)
}

fn check_holder(path: &std::path::Path) -> Result<bool, String> {
    if let Some(fd) = std::env::var_os(CHECK_FD)
        && holder(
            fd.to_string_lossy()
                .parse()
                .map_err(|_| format!("invalid {CHECK_FD}"))?,
            path,
        )?
    {
        return Ok(true);
    }
    Ok(false)
}

fn take(s: &Settings) -> Result<Hold, String> {
    let path = lock_path(s)?;
    if check_holder(&path)? {
        return Ok(Hold::Check(Mutex::default()));
    }
    Ok(Hold::Serial {
        _guard: take_at(s, path)?,
    })
}

/// Fresh file for this holder's slots, seconds and low bytes, or `no-slot` if admission
/// failed before launching the command. Never infer the latter from exit 75 alone.
pub const STATS_ENV: &str = "LEO_CHECK_GPU_STATS";

/// `leo-check gpu-lock CMD...`: keep the GPU lock across nextest and its descendants.
/// Queue and preflight here, before any test's timeout; sample through the child's exit.
pub fn run_check(cmd: impl IntoIterator<Item = impl AsRef<std::ffi::OsStr>>) -> i32 {
    let mut args = cmd.into_iter();
    let Some(program) = args.next() else {
        eprintln!("usage: leo-check gpu-lock CMD...");
        return 2;
    };
    let mut command = Command::new(program);
    command.args(args);
    let stats = std::env::var_os(STATS_ENV).map(PathBuf::from);
    command.env_remove(STATS_ENV);
    match run_with_stats(&process_settings(), &mut command, stats.as_deref()) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("gpu-lock: {e}");
            75
        }
    }
}

#[cfg(test)]
fn run_locked(s: &Settings, command: &mut Command) -> Result<i32, String> {
    run_with_stats(s, command, None)
}

fn run_with_stats(
    s: &Settings,
    command: &mut Command,
    stats: Option<&Path>,
) -> Result<i32, String> {
    let report = |line: &str| {
        if let Some(path) = stats
            && let Err(e) = File::create_new(path).and_then(|mut f| writeln!(f, "{line}"))
        {
            (s.note)(&format!("gpu-lock: {}: {e}", path.display()));
        }
    };
    let start = Instant::now();
    let guard = take_at(s, lock_path(s)?)?;
    (s.note)(&format!(
        "gpu-lock: lock wait {:.2} s",
        start.elapsed().as_secs_f64()
    ));
    let slots = choose_slots(s).inspect_err(|_| report("no-slot"))?;
    let short = short_path(&s.path);
    if let Err(e) = std::fs::remove_file(&short)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        return Err(format!("remove {}: {e}", short.display()));
    }
    let fd = guard.fd();
    command
        .env(CHECK_FD, fd.to_string())
        .env(SLOTS_ENV, slots.to_string());
    // SAFETY: only async-signal-safe fcntl in the forked child, on the live guard's fd.
    unsafe {
        command.pre_exec(move || {
            if libc::fcntl(fd, libc::F_SETFD, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let run = Instant::now();
    let mut child = command.spawn().map_err(|e| format!("start nextest: {e}"))?;
    let mut low = None;
    let mut stopping = false;
    loop {
        // a failed sample is only missing from the report: the tests go on
        if let Ok(now) = (s.available)() {
            low = Some(low.map_or(now, |low: u64| low.min(now)));
        }
        if !stopping && short.exists() {
            stopping = true;
            (s.note)("gpu-lock: a test was refused for memory; stopping the GPU tests");
            // SAFETY: a signal to our own child, not reaped yet.
            unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
        }
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            let elapsed = run.elapsed().as_secs_f64();
            let bytes = low.map_or_else(|| "unknown".to_owned(), |n| n.to_string());
            report(&format!("{slots} {elapsed:.2} {bytes}"));
            eprintln!(
                "gpu-lock: tests {elapsed:.2} s; lowest available memory (50 ms samples): {}",
                low.map_or("unknown".into(), |low| format!("{:.2} GB", gb(low)))
            );
            (s.run_end)();
            if let Ok(why) = std::fs::read_to_string(&short) {
                return Err(why);
            }
            return Ok(status
                .code()
                .unwrap_or_else(|| 128 + status.signal().unwrap_or_default()));
        }
        sleep(Duration::from_millis(50));
    }
}

/// Under the verified peer grant, before preparing fixtures: can one test fit after
/// bounded handback? This reserves nothing; `gpu-lock` chooses again after preparation.
pub fn preflight_check() -> Result<(), String> {
    let mut s = process_settings();
    s.note = &|_| {}; // Only the actual holder reports its slots.
    choose_slots(&s).map(|_| ())
}

/// The most slots the memory available now allows, said when fewer than [`SLOTS`] and why; an error when not even one
/// test could run. While the last of n tests starts, the n - 1 beside it may already have taken their slots, and it
/// needs n more: 2 n - 1 at the start. Settles for the first slot only.
fn choose_slots(s: &Settings) -> Result<u64, String> {
    let at_start = |slots| needed(2 * slots - 1, 0);
    let (first, available) = settled(s, at_start(1))?;
    let Some(slots) = (1..=SLOTS).rev().find(|&n| available >= at_start(n)) else {
        return Err(format!(
            "not enough memory for the GPU tests: {:.1} GB available ({:.1} GB at the first reading), one test at a time \
             needs {:.1} GB (a slot {:.1} GB + floor {:.1} GB + margin {:.1} GB); {}. Not waiting for it: this check's \
             locks may be what keeps the memory in use",
            gb(available),
            gb(first),
            gb(at_start(1)),
            gb(SLOT),
            gb(FLOOR_BYTES),
            gb(MARGIN),
            memory_holder(s)
        ));
    };
    if slots < SLOTS {
        (s.note)(&format!(
            "gpu-lock: running with {slots} of {SLOTS} GPU slots, so more slowly: {:.1} GB available, {SLOTS} slots \
             need {:.1} GB; {}",
            gb(available),
            gb(at_start(SLOTS)),
            memory_holder(s)
        ));
    }
    Ok(slots)
}

/// The weight segments resident on this host, as far as Leo's state dir says, and what to do about them before `again`
/// is rerun. None without one.
fn resident(s: &Settings, again: &str) -> Option<String> {
    // Admission state is authoritative only on the lock host. For a lease, give
    // local advice only if we can identify its record as a lock-host grant.
    use crate::authority::{FD_RECORD, GrantRecord, read_record};
    if let Some(lease) = std::env::var_os(crate::LEASE_ENV)
        && !read_record(FD_RECORD).is_ok_and(|bytes| {
            GrantRecord::decode(&bytes).is_ok_and(|r| std::ffi::OsStr::new(&r.grant_id) == lease)
        })
    {
        return Some(
            "check resident weights and users with `leoctl status` on the lock host".into(),
        );
    }
    let segments = resident_segments(s.path.parent().unwrap_or(std::path::Path::new("")));
    (!segments.is_empty()).then(|| {
        format!(
            "resident here: {}. To free it, run `leoctl request-release` once its users are done (`leoctl status` lists \
             them), then rerun {again}",
            segments.join(", ")
        )
    })
}

/// Who has the memory that the routine check lacks, and what to do: [`resident`], or an unknown process.
fn memory_holder(s: &Settings) -> String {
    resident(s, "the check").unwrap_or_else(|| {
        "no resident weight segment found, so another process has the memory: stop it, then rerun the check"
            .into()
    })
}

/// The segments resident on this host under the state dir `state`: live scoped generations.
fn resident_segments(state: &std::path::Path) -> Vec<String> {
    let mut found = Vec::new();
    let hosts = std::fs::read_dir(crate::Layout::new(state).admission_dir().join("segment"));
    for dir in hosts.into_iter().flatten().flatten() {
        let Some(host) = dir.file_name().to_str().and_then(|n| n.parse().ok()) else {
            continue;
        };
        if let Ok(roots) = crate::SegmentRoots::new(host, &dir.path())
            && let Ok(Some(ad)) = crate::read_advert(&roots)
            && crate::probe(&roots, &ad.generation, &ad.epoch).is_ok()
        {
            found.push(format!("weight segment, generation {}", ad.generation));
        }
    }
    found
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}

fn lock_path(s: &Settings) -> Result<PathBuf, String> {
    if std::env::var_os(crate::LEASE_ENV).is_some() {
        leased_path(&s.path)
    } else {
        unleased_path(&s.path, held_by_acquire())
    }
}

pub(crate) fn unleased_path(path: &std::path::Path, nested: bool) -> Result<PathBuf, String> {
    if nested {
        Err(format!(
            "{}={} is not trusted without a lease for GPU test lock {}",
            crate::GPU_LOCK_ENV,
            crate::GPU_LOCK_HELD,
            path.display()
        ))
    } else {
        Ok(path.to_path_buf())
    }
}

fn take_at(s: &Settings, path: PathBuf) -> Result<GpuGuard, String> {
    let f =
        crate::gpu::open(&path).map_err(|e| format!("GPU test lock {}: {e}", path.display()))?;
    let start = Instant::now();
    let mut waits = Waiter::new(s);
    loop {
        match try_flock(&f, &path) {
            Ok(true) => return Ok(GpuGuard::new(f)),
            Ok(false) => {}
            Err(e) => return Err(format!("GPU test lock {}: {e}", path.display())),
        }
        let held = || format!("held by {}", gpu_lock_holder(&path));
        let msg = |what: &str| format!("{what} for GPU tests ({}): {}", path.display(), held());
        if start.elapsed() >= s.timeout {
            return Err(format!(
                "timed out after {} s waiting for GPU tests ({}): {}; another test process or `leoctl acquire` run holds the \
                 GPU test lock (set {TIMEOUT_ENV} to wait longer)",
                s.timeout.as_secs_f64(),
                path.display(),
                held()
            ));
        }
        waits.say(start, &msg("waiting"), &msg("still waiting"));
        sleep(LOCK_POLL.min(s.timeout.saturating_sub(start.elapsed())));
    }
}

/// Under a lease: `<path>.run` when this process's descriptors hold the GPU lock at `path`
/// ([`crate::authority::lease_gpu`]), else an error at once, saying why (no wait for the lock its own lease holds).
fn leased_path(path: &std::path::Path) -> Result<PathBuf, String> {
    crate::authority::lease_gpu(path).map_err(|why| {
        format!(
            "a GPU test under a lease needs the lease to hold the GPU lock {}: {why}",
            path.display()
        )
    })?;
    let mut run = path.as_os_str().to_owned();
    run.push(".run");
    Ok(PathBuf::from(run))
}

/// Whether `bytes` more leave the floor of the `available` ones, outside the routine check; its only error is that they
/// do not. For one reading, no wait (see the module doc).
fn serial_memory(s: &Settings, available: u64, bytes: u64) -> Result<(), String> {
    let need = bytes.saturating_add(FLOOR_BYTES);
    if available >= need {
        return Ok(());
    }
    Err(format!(
        "not enough memory for a GPU test: {:.1} GB available, needs {:.1} GB (declared {:.1} GB + floor {:.1} GB); {}. \
         Not waiting for it: this test's locks may be what keeps the memory in use",
        gb(available),
        gb(need),
        gb(bytes),
        gb(FLOOR_BYTES),
        resident(s, "the test").unwrap_or_else(|| {
            "no resident weight segment found, so other processes have it, or earlier tests' fixtures in this process: \
             free some, or rerun the test alone"
                .into()
        })
    ))
}

/// Gives up this process's test, which could not run for lack of memory (`why`; see the module doc). Under the
/// routine check's hold the test fails and the run stops. Elsewhere the process says so on stderr, records it for its
/// launcher ([`REFUSAL_ENV`]) and exits with [`REFUSED`], which frees its GPU lock. No destructor runs then: a test
/// that launched children stops them and removes its files first.
pub fn refuse_memory(why: &str) -> ! {
    let s = process_settings();
    if let Some(Ok(Hold::Check(_))) = PROCESS.held.get() {
        panic!("{}", stop_check(&s, why));
    }
    if let Some(path) = std::env::var_os(REFUSAL_ENV).map(PathBuf::from)
        && let Err(e) = record_refusal(&path, why)
    {
        (s.note)(&format!("record the refusal in {}: {e}", path.display()));
    }
    (s.note)(&format!(
        "{}: not run (nor the tests left in this process): {why}",
        // libtest names a test's thread after it
        std::thread::current().name().unwrap_or("a GPU test")
    ));
    // SAFETY: ends the process at once. Not `exit`: MLX's static destructors, run beside other threads, could hang or
    // crash, which would keep the lock or change the status.
    unsafe { libc::_exit(REFUSED) }
}

/// A refusal as its process records it.
#[derive(serde::Serialize, serde::Deserialize)]
struct Refusal {
    pid: u32,
    why: String,
}

/// Records this process's refusal in a new file at `path`; an existing one is someone else's and stays.
fn record_refusal(path: &Path, why: &str) -> std::io::Result<()> {
    let refusal = Refusal {
        pid: std::process::id(),
        why: why.to_string(),
    };
    File::create_new(path)?.write_all(&serde_json::to_vec(&refusal)?)
}

/// Why the process `pid`, started with [`REFUSAL_ENV`] set to `path` and ended with `status`, was refused for memory.
/// None when it was not, or when that is not proven: another status, or no whole record of that very process.
pub fn memory_refusal(path: &Path, pid: u32, status: ExitStatus) -> Option<String> {
    if status.code() != Some(REFUSED) {
        return None;
    }
    let refusal: Refusal = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    (refusal.pid == pid && !refusal.why.is_empty()).then_some(refusal.why)
}

/// The message of a wait: `first` once, then `again` every `beat`.
struct Waiter<'a> {
    s: &'a Settings<'a>,
    last: Option<Instant>,
}

impl<'a> Waiter<'a> {
    fn new(s: &'a Settings<'a>) -> Self {
        Waiter { s, last: None }
    }

    fn say(&mut self, start: Instant, first: &str, again: &str) {
        match self.last {
            None => (self.s.note)(first),
            Some(t) if t.elapsed() >= self.s.beat => {
                (self.s.note)(&format!("{again} ({} s so far)", start.elapsed().as_secs()))
            }
            Some(_) => return,
        }
        self.last = Some(Instant::now());
    }
}

/// The settings of this process: `gpu.lock` in Leo's state dir, [`TIMEOUT_ENV`], measured availability or
/// [`AVAILABLE_ENV`], messages on stderr.
fn process_settings() -> Settings<'static> {
    fn env_u64(name: &str) -> Option<u64> {
        let v = std::env::var(name).ok()?;
        Some(
            v.trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name}={v:?} is not a number")),
        )
    }
    fn available() -> std::io::Result<u64> {
        env_u64(AVAILABLE_ENV).map_or_else(live_available_bytes, Ok)
    }
    fn note(m: &str) {
        // not eprintln!: libtest would capture that and show it only for a failed test
        let _ = writeln!(std::io::stderr(), "{m}");
    }
    Settings {
        path: gpu_lock_path(),
        timeout: env_u64(TIMEOUT_ENV).map_or(DEFAULT_TIMEOUT, Duration::from_secs),
        // a simulated reading would not change
        settle: if std::env::var_os(AVAILABLE_ENV).is_some() {
            Duration::ZERO
        } else {
            SETTLE
        },
        beat: BEAT,
        slots: env_u64(SLOTS_ENV).map_or(1, |n| n.clamp(1, SLOTS)),
        available: &available,
        give_back: &|| crate::give_back::give_back(&leo_paths::cache_dir()),
        run_end: &crate::give_back::at_run_end,
        note: &note,
    }
}

static PROCESS: ProcessLock = ProcessLock::new();

/// The most a process waits for the Metal cache gate. The tests of at most two other slots are ahead of it, or the
/// other children of its own test (they take the gate too), and a holder keeps the gate for one tiny kernel: measured
/// 0.01 to 0.2 s, so 10 s means that the holder hangs. The check's GPU profiles kill a test at 5 s plus this
/// (.config/nextest.toml; tools/test_check_lock.py compares them).
pub const GATE_WAIT: Duration = Duration::from_secs(10);
/// Where the routine check collects the waits for the gate, one JSON object per line. tools/nextest-report.py
/// subtracts them from the time of the test that had to wait.
pub const GATE_WAITS_ENV: &str = "LEO_METAL_GATE_WAITS";

/// Takes the gate at `path` and writes this process and its nextest test into it. A wait, also one that fails, is
/// recorded in `waits`.
fn context_gate(
    path: &std::path::Path,
    timeout: Duration,
    waits: Option<&std::path::Path>,
) -> Result<GpuGuard, String> {
    let f = crate::gpu::open(path).map_err(|e| e.to_string())?;
    let mut got = try_flock(&f, path).map_err(|e| e.to_string())?;
    if !got {
        let (began, start) = (SystemTime::now(), Instant::now());
        while !got && start.elapsed() < timeout {
            sleep(Duration::from_millis(1));
            got = try_flock(&f, path).map_err(|e| e.to_string())?;
        }
        let waited = start.elapsed();
        if let Some(file) = waits {
            record_wait(file, began, waited).map_err(|e| {
                format!("record a Metal cache gate wait in {}: {e}", file.display())
            })?;
        }
        if !got {
            // the holder wrote its name when it took the gate
            let since = std::fs::metadata(path).and_then(|m| m.modified()).ok();
            let held = since
                .and_then(|t| t.elapsed().ok())
                .map(|d| format!(" for {:.1} s", d.as_secs_f64()))
                .unwrap_or_default();
            return Err(format!(
                "timed out after {:.1} s waiting for the Metal cache gate {}: held by {}{held}; another process keeps \
                 it, this is not a slow test",
                waited.as_secs_f64(),
                path.display(),
                gpu_lock_holder(path)
            ));
        }
    }
    let test = std::env::var("NEXTEST_TEST_NAME").unwrap_or_default();
    Ok(GpuGuard::named(
        f,
        format!("{} {test}", holder_name()).trim_end(),
    ))
}

/// Appends one line with a single write, so concurrent processes' lines stay whole. A test's children inherit its
/// names, so its lines may overlap in time.
fn record_wait(file: &std::path::Path, began: SystemTime, waited: Duration) -> std::io::Result<()> {
    let name = |key| std::env::var(key).map_err(|e| std::io::Error::other(format!("{key}: {e}")));
    let start = began
        .duration_since(UNIX_EPOCH)
        .map_err(std::io::Error::other)?;
    let line = serde_json::json!({
        "binary": name("NEXTEST_BINARY_ID")?,
        "test": name("NEXTEST_TEST_NAME")?,
        "start": start.as_secs_f64(),
        "end": (start + waited).as_secs_f64(),
    });
    crate::gpu::open(file)?.write_all(format!("{line}\n").as_bytes())
}

/// Serialize the first launch only, under the routine check's holder. CoreFSCache can
/// otherwise fail its own data-file flock for ~200 ms and invalidate a whole cache.
/// `prepare` runs before the gate, in parallel with other processes: everything slow that does not open those caches
/// (the device, the embedded metallib). Only the step it returns runs inside.
/// The file stays in place; closing the descriptor (including process death) releases it.
pub fn init_context<O: FnOnce()>(prepare: impl FnOnce() -> O) {
    static CONTEXT: std::sync::Once = std::sync::Once::new();
    if let Some(path) = check_context_lock() {
        CONTEXT.call_once(|| {
            let open = prepare();
            let waits = std::env::var_os(GATE_WAITS_ENV).map(PathBuf::from);
            let _gate =
                context_gate(&path, GATE_WAIT, waits.as_deref()).unwrap_or_else(|e| panic!("{e}"));
            open();
        });
    }
}

/// Path of the context gate under a proven check hold. Normally called after taking the
/// process's GPU turn. A child launched under its parent's existing memory reservation
/// has no turn of its own: re-prove the inherited descriptor without reserving more slots.
pub fn check_context_lock() -> Option<PathBuf> {
    let under_check = match PROCESS.held.get() {
        Some(Ok(Hold::Check(_))) => true,
        Some(_) => false,
        None if std::env::var_os(CHECK_FD).is_some() => lock_path(&process_settings())
            .and_then(|path| check_holder(&path))
            .expect("check GPU holder"),
        None => false,
    };
    under_check.then(|| gpu_lock_path().with_extension("lock.metal"))
}

/// A test's turn on the GPU in this process; see [`gpu_test_lock`].
pub type TestTurn = MutexGuard<'static, ()>;

/// Blocks until this test may use the GPU: the process holds the GPU test lock (taken at the first call, kept until
/// the process exits) and no other test of the process is in. Panics, saying why, when the lock does not come within
/// the timeout. `peak` is the test's declared peak memory in bytes (0 for a small test): unless `peak` + 24 GB are
/// available now, the test is given up ([`refuse_memory`]). Under the routine check's hold it needs more ([`needed`])
/// and may take a moment to find it ([`SETTLE`]), and a second turn in the process panics ([`SECOND_TURN`]). Hold the
/// result for the whole test.
pub fn gpu_test_lock(peak: u64) -> TestTurn {
    let s = process_settings();
    let (turn, hold) = PROCESS.turn(&s).unwrap_or_else(|e| panic!("{e}"));
    // still in its turn, so no other test starts while a refused one gives up
    admit(&s, Some(hold), peak, false);
    turn
}

/// For a test (holding its turn, or its parent's) that is about to allocate `bytes` more than it declared, such as a
/// fixture shared by the process's tests: gives the test up ([`refuse_memory`]) unless `bytes` + 24 GB are available.
pub fn require_memory(bytes: u64) {
    let hold = PROCESS.held.get().and_then(|h| h.as_ref().ok());
    admit(&process_settings(), hold, bytes, true);
}

fn admit(s: &Settings, hold: Option<&Hold>, bytes: u64, fixture: bool) {
    match hold {
        Some(check @ Hold::Check(_)) => check
            .check_memory(s, bytes, fixture)
            .unwrap_or_else(|e| panic!("{e}")),
        _ => {
            let available = read(s).unwrap_or_else(|e| panic!("{e}"));
            serial_memory(s, available, bytes).unwrap_or_else(|why| refuse_memory(&why))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::is_held;
    use std::os::fd::AsRawFd;
    use std::process::Stdio;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn settings<'a>(
        path: &Path,
        timeout: Duration,
        available: &'a (dyn Fn() -> std::io::Result<u64> + Sync),
        note: &'a (dyn Fn(&str) + Sync),
    ) -> Settings<'a> {
        Settings {
            path: path.to_path_buf(),
            timeout,
            settle: Duration::ZERO,
            beat: Duration::from_millis(100),
            slots: SLOTS,
            available,
            give_back: &|| panic!("unexpected give-back"),
            run_end: &|| {},
            note,
        }
    }

    const PLENTY: &(dyn Fn() -> std::io::Result<u64> + Sync) = &|| Ok(u64::MAX);
    const UNREADABLE: &(dyn Fn() -> std::io::Result<u64> + Sync) =
        &|| Err(std::io::Error::other("no vm_stat"));

    #[test]
    fn the_process_keeps_the_lock_between_tests_and_a_second_one_waits() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        let (first, second) = (ProcessLock::new(), ProcessLock::new());
        let notes = Mutex::new(Vec::new());
        let note = |m: &str| notes.lock().unwrap().push(m.to_string());
        let quiet = |_: &str| {};
        drop(
            first
                .enter(&settings(&p, Duration::from_secs(5), PLENTY, &quiet), 0)
                .unwrap(),
        );
        // the first test is over: the lock stays held
        assert!(is_held(&p).unwrap());
        drop(
            first
                .enter(&settings(&p, Duration::from_secs(5), PLENTY, &quiet), 0)
                .unwrap(),
        );
        // another process (a second lock, its own open file) waits, says so once and again, then times out
        let t = Instant::now();
        let e = second
            .enter(&settings(&p, Duration::from_millis(450), PLENTY, &note), 0)
            .unwrap_err();
        assert!(t.elapsed() >= Duration::from_millis(450));
        assert!(
            e.contains("timed out after 0.45 s waiting for GPU tests"),
            "{e}"
        );
        assert!(e.contains(&format!("pid {}", std::process::id())), "{e}");
        {
            let n = notes.lock().unwrap();
            assert!(n[0].starts_with("waiting for GPU tests ("), "{n:?}");
            assert!(
                n[0].contains(&format!("held by pid {}", std::process::id())),
                "{n:?}"
            );
            assert!(n.len() >= 3, "{n:?}");
            assert!(n[1].starts_with("still waiting for GPU tests ("), "{n:?}");
            assert_eq!(n.iter().filter(|m| m.starts_with("waiting")).count(), 1);
        }
        // the failure is kept: the next test fails at once
        let t = Instant::now();
        assert!(
            second
                .enter(&settings(&p, Duration::from_secs(5), PLENTY, &quiet), 0)
                .is_err()
        );
        assert!(t.elapsed() < Duration::from_millis(100));
        // the first process ends: a new one gets the lock
        drop(first);
        let third = ProcessLock::new();
        drop(
            third
                .enter(&settings(&p, Duration::from_secs(5), PLENTY, &quiet), 0)
                .unwrap(),
        );
    }

    #[test]
    fn tests_of_one_process_take_turns() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        let lock = ProcessLock::new();
        let quiet = |_: &str| {};
        let s = settings(&p, Duration::from_secs(5), PLENTY, &quiet);
        let inside = AtomicU64::new(0);
        std::thread::scope(|sc| {
            for _ in 0..4 {
                sc.spawn(|| {
                    for _ in 0..5 {
                        let _t = lock.enter(&s, 0).unwrap();
                        assert_eq!(inside.fetch_add(1, Ordering::SeqCst), 0);
                        sleep(Duration::from_millis(2));
                        inside.fetch_sub(1, Ordering::SeqCst);
                    }
                });
            }
        });
    }

    #[test]
    fn a_test_needs_its_peak_plus_the_floor_and_never_waits_for_it() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        let lock = ProcessLock::new();
        let (avail, readings) = (AtomicU64::new(40_000_000_000), AtomicU64::new(0));
        let available = || {
            readings.fetch_add(1, Ordering::SeqCst);
            Ok(avail.load(Ordering::SeqCst))
        };
        let s = settings(&p, DEFAULT_TIMEOUT, &available, &|m| panic!("{m}"));
        // enough for a peak of 16 GB (40 >= 16 + 24), not for 17 GB
        drop(lock.enter(&s, 16_000_000_000).unwrap());
        let e = lock.enter(&s, 17_000_000_000).unwrap_err();
        assert!(
            e.contains("40.0 GB available, needs 41.0 GB (declared 17.0 GB + floor 24.0 GB)"),
            "{e}"
        );
        // memory that drops during a test, before its fixture
        let turn = lock.enter(&s, 0).unwrap();
        avail.store(29_000_000_000, Ordering::SeqCst);
        let hold = lock.held.get().unwrap().as_ref().unwrap();
        hold.check_memory(&s, 5_000_000_000, true).unwrap();
        avail.store(28_999_999_999, Ordering::SeqCst);
        hold.check_memory(&s, 5_000_000_000, true).unwrap_err();
        drop(turn);
        // and before a later test: one that declares nothing still needs the floor
        avail.store(FLOOR_BYTES - 1, Ordering::SeqCst);
        assert!(lock.enter(&s, 0).is_err());
        assert_eq!(readings.load(Ordering::SeqCst), 6);
        // no reading, no test
        let s = settings(&p, DEFAULT_TIMEOUT, UNREADABLE, &|m| panic!("{m}"));
        let e = lock.enter(&s, 0).unwrap_err();
        assert!(
            e.contains("cannot read the available memory: no vm_stat"),
            "{e}"
        );
    }

    #[test]
    fn only_the_exclusive_descriptor_proves_the_hold() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        let f = crate::gpu::open(&p).unwrap();
        let fd = f.as_raw_fd();
        assert!(holder(fd, &p).unwrap_err().contains("exclusively"));
        let other = crate::gpu::open(&p).unwrap();
        assert!(try_flock(&f, &p).unwrap());
        assert!(holder(fd, &p).unwrap());
        assert!(
            holder(other.as_raw_fd(), &p)
                .unwrap_err()
                .contains("exclusively")
        );
    }

    #[test]
    fn check_reserves_slots_through_process_exit_and_not_in_other_state_dirs() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("leo/gpu.lock");
        let s = settings(&p, Duration::ZERO, PLENTY, &|_| {});
        let mut child = child_cmd(d.path(), "crash");
        child
            .env(TIMEOUT_ENV, "0")
            .env(AVAILABLE_ENV, u64::MAX.to_string());
        let two = Hold::Check(Mutex::default());
        two.check_memory(&s, SLOT + 1, false).unwrap();
        assert_eq!(run_locked(&s, &mut child).unwrap(), 42);
        let last = Hold::Check(Mutex::default());
        last.check_memory(&s, 0, false).unwrap();
        let extra = Hold::Check(Mutex::default());
        assert!(
            extra
                .check_memory(&s, 0, false)
                .unwrap_err()
                .contains("add threads-required")
        );
        assert!(
            last.check_memory(&s, SLOT + 1, true)
                .unwrap_err()
                .contains("threads-required")
        );
        let other = tempfile::tempdir().unwrap();
        let mut child = child_cmd(other.path(), "serial");
        child.env(AVAILABLE_ENV, u64::MAX.to_string());
        assert_eq!(run_locked(&s, &mut child).unwrap(), 0);
    }

    /// The slots a run over `available` bytes gives its command, and its messages.
    fn slots_with(path: &Path, available: u64) -> (Result<i32, String>, String) {
        let notes = Mutex::new(Vec::new());
        let note = |m: &str| notes.lock().unwrap().push(m.to_string());
        let get = || Ok(available);
        // a wait of any length would fail the callers' time bound
        let s = settings(path, Duration::from_secs(60), &get, &note);
        let mut c = Command::new("sh");
        c.args(["-c", "exit $LEO_GPU_SLOTS"]);
        let r = run_locked(&s, &mut c);
        (r, notes.into_inner().unwrap().join("\n"))
    }

    #[test]
    fn holder_reports_admission_separately_from_a_command_exiting_75() {
        let d = tempfile::tempdir().unwrap();
        let run = |name, bytes| {
            let file = d.path().join(name);
            // A concurrent test may briefly inherit the first lock across fork.
            let path = file.with_extension("lock");
            let available = || Ok(bytes);
            let s = settings(&path, Duration::ZERO, &available, &|_| {});
            let status =
                run_with_stats(&s, Command::new("sh").args(["-c", "exit 75"]), Some(&file));
            (status, std::fs::read_to_string(file).unwrap())
        };
        let (status, line) = run("short", 56_999_999_999);
        assert!(status.is_err());
        assert_eq!(line, "no-slot\n");
        let (status, line) = run("ran", 57_000_000_000);
        assert_eq!(status, Ok(75));
        assert!(line.starts_with("1 ") && line.ends_with(" 57000000000\n"));
    }

    #[test]
    fn a_run_takes_the_slots_its_memory_allows_or_fails_at_once() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        let t = Instant::now();
        for (available, slots) in [
            (57_000_000_000, 1),
            (120_999_999_999, 1),
            (121_000_000_000, 2),
            (184_999_999_999, 2),
            (185_000_000_000, 3),
            (u64::MAX, 3),
        ] {
            let (r, notes) = slots_with(&p, available);
            assert_eq!(r, Ok(slots), "{available}");
            let fewer = notes.contains(&format!("running with {slots} of 3 GPU slots"));
            assert_eq!(fewer, slots < 3, "{notes}");
            assert_eq!(
                notes.contains("no resident weight segment found"),
                fewer,
                "{notes}"
            );
        }
        for available in [0, FLOOR_BYTES, 56_999_999_999] {
            let e = slots_with(&p, available).0.unwrap_err();
            assert!(
                e.contains("not enough memory for the GPU tests: ")
                    && e.contains("needs 57.0 GB (a slot 32.0 GB + floor 24.0 GB + margin 1.0 GB)"),
                "{e}"
            );
            assert!(!is_held(&p).unwrap());
        }
        assert!(t.elapsed() < Duration::from_secs(30));
    }

    #[test]
    fn a_short_run_names_the_resident_scoped_segment() {
        let d = crate::testutil::Scratch::short();
        let p = d.path().join("gpu.lock");
        let dir = d.path().join("admission/segment/1");
        std::fs::create_dir_all(dir.parent().unwrap()).unwrap();
        let roots = crate::SegmentRoots::new(1, &dir).unwrap();
        let (g, epoch) = (crate::random_id().unwrap(), crate::random_id().unwrap());
        let server = crate::segment_tests::serve(crate::segment_tests::published(
            &d, &roots, &g, &epoch, 0b11,
        ));
        let named = |m: &str| {
            m.contains(&format!("generation {g}")) && m.contains("leoctl request-release")
        };
        let (r, notes) = slots_with(&p, 75_000_000_000);
        assert_eq!(r, Ok(1));
        assert!(named(&notes), "{notes}");
        let e = slots_with(&p, 50_000_000_000).0.unwrap_err();
        assert!(named(&e), "{e}");
        // a test that finds the memory gone says it too
        let (low, given) = (|| Ok(FLOOR_BYTES), AtomicU64::new(0));
        let give_back = || {
            given.fetch_add(1, Ordering::SeqCst);
        };
        let mut s = settings(&p, Duration::ZERO, &low, &|_| {});
        (s.settle, s.give_back) = (Duration::from_millis(100), &give_back);
        let t = Instant::now();
        let e = Hold::Check(Mutex::default())
            .check_memory(&s, 0, false)
            .unwrap_err();
        // after looking for it for the time given
        assert!(t.elapsed() >= s.settle && t.elapsed() < PROMPT);
        assert!(given.load(Ordering::SeqCst) > 0);
        assert!(e.contains("memory short") && named(&e), "{e}");
        // and one outside the check, which is to be rerun by itself
        let e = serial_memory(&s, FLOOR_BYTES, 1).unwrap_err();
        assert!(named(&e) && e.contains("then rerun the test"), "{e}");
        drop(server);
        let e = slots_with(&p, 50_000_000_000).0.unwrap_err();
        assert!(e.contains("no resident weight segment found"), "{e}");
    }

    #[test]
    fn a_test_needs_every_slot_of_its_run_or_its_larger_declaration() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        // (slots, declared, fixture, needed)
        for (slots, bytes, fixture, need) in [
            (1, 0, false, 57_000_000_000),
            (1, 5_000_000_000, false, 57_000_000_000),
            (1, SLOT + 1, false, 57_000_000_001),
            (2, 0, false, 89_000_000_000),
            (2, SLOT + 1, false, 89_000_000_000),
            (3, 5_000_000_000, false, 121_000_000_000),
            (3, SLOTS * SLOT, false, 121_000_000_000),
            // a fixture load: its own bytes and the floor
            (1, 14_800_000_000, true, 38_800_000_000),
            (3, 14_800_000_000, true, 38_800_000_000),
        ] {
            for short in [0, 1] {
                let get = || Ok(need - short);
                let mut s = settings(&p, Duration::ZERO, &get, &|_| {});
                s.slots = slots;
                let r = Hold::Check(Mutex::default()).check_memory(&s, bytes, fixture);
                assert_eq!(r.is_ok(), short == 0, "{slots} {bytes} {fixture}: {r:?}");
                assert!(r.is_ok() || r.unwrap_err().contains("memory short"));
            }
        }
        assert_eq!(needed_alone(5_000_000_000), 57_000_000_000);
        assert_eq!(needed_alone(SLOT + 1), 57_000_000_001);
        assert_eq!(needed_alone(u64::MAX), u64::MAX);
    }

    /// The least available memory that `admits`.
    fn least(admits: impl Fn(u64) -> bool) -> u64 {
        let (mut no, mut yes) = (0, 1_000_000_000_000);
        assert!(!admits(no) && admits(yes));
        while yes - no > 1 {
            let mid = no + (yes - no) / 2;
            if admits(mid) {
                yes = mid;
            } else {
                no = mid;
            }
        }
        yes
    }

    /// The rule that keeps the host safe: whatever the tests of a run already hold when one starts, what they may
    /// still take together leaves the floor.
    #[test]
    fn the_test_that_starts_last_leaves_the_floor() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        for slots in 1..=SLOTS {
            let starts = |available, declared| {
                let get = || Ok(available);
                let mut s = settings(&p, Duration::ZERO, &get, &|_| {});
                s.slots = slots;
                Hold::Check(Mutex::default())
                    .check_memory(&s, declared, false)
                    .is_ok()
            };
            for declared in [0, 5_000_000_000, SLOT, SLOT + 1, SLOTS * SLOT] {
                let last = least(|a| starts(a, declared));
                let take = declared.max(slots * SLOT);
                assert!(last >= FLOOR_BYTES + take, "{slots} {declared}: {last}");
            }
            // and that test does start in a run of so many slots, after the others took theirs
            let run = least(|a| {
                let get = || Ok(a);
                choose_slots(&settings(&p, Duration::ZERO, &get, &|_| {})).is_ok_and(|n| n >= slots)
            });
            assert!(starts(run - (slots - 1) * SLOT, 0), "{slots}: {run}");
        }
    }

    #[test]
    fn a_short_start_gives_the_fixtures_back_and_reads_again() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        // the memory before a give-back and after each one, for a start that needs 57 GB
        for memory in [
            &[57_000_000_000][..],
            &[43_500_000_000, 65_000_000_000],
            &[56_000_000_000, 79_000_000_000],
            // the last test's memory is not back at once
            &[43_500_000_000, 50_000_000_000, 57_000_000_000],
        ] {
            for run in [true, false] {
                let (given, readings) = (AtomicU64::new(0), AtomicU64::new(0));
                let get = || {
                    readings.fetch_add(1, Ordering::SeqCst);
                    Ok(memory[given.load(Ordering::SeqCst) as usize])
                };
                let give_back = || {
                    given.fetch_add(1, Ordering::SeqCst);
                };
                let mut s = settings(&p, Duration::ZERO, &get, &|_| {});
                (s.settle, s.give_back, s.slots) = (PROMPT, &give_back, 1);
                if run {
                    assert_eq!(choose_slots(&s), Ok(1));
                } else {
                    Hold::Check(Mutex::default())
                        .check_memory(&s, 0, false)
                        .unwrap();
                }
                assert_eq!(given.load(Ordering::SeqCst), memory.len() as u64 - 1);
                assert_eq!(readings.load(Ordering::SeqCst), memory.len() as u64);
            }
        }
    }

    #[test]
    fn a_fixture_load_reads_once_and_gives_nothing_back() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        let readings = AtomicU64::new(0);
        let get = || {
            readings.fetch_add(1, Ordering::SeqCst);
            Ok(38_799_999_999)
        };
        // its give-back panics
        let mut s = settings(&p, Duration::ZERO, &get, &|_| {});
        s.settle = PROMPT;
        Hold::Check(Mutex::default())
            .check_memory(&s, 14_800_000_000, true)
            .unwrap_err();
        assert_eq!(readings.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_peer_does_not_infer_residency_from_its_own_state() {
        let d = tempfile::tempdir().unwrap();
        let out = child_cmd(d.path(), "peer-memory")
            .env(crate::LEASE_ENV, "peer")
            .env(AVAILABLE_ENV, "56000000000")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn a_simulated_reading_is_final() {
        let d = tempfile::tempdir().unwrap();
        for simulated in [true, false] {
            let mut child = child_cmd(d.path(), &format!("simulated:{simulated}"));
            if simulated {
                child.env(AVAILABLE_ENV, "43500000000");
            }
            assert!(child.status().unwrap().success(), "{simulated}");
        }
    }

    #[test]
    fn a_failed_reading_stops_a_start_but_not_the_running_tests() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        let readings = AtomicU64::new(0);
        let get = || match readings.fetch_add(1, Ordering::SeqCst) {
            0 => PLENTY(),
            _ => UNREADABLE(),
        };
        let run = |available| {
            let mut c = Command::new("sh");
            c.args(["-c", "sleep 0.2; exit 3"]);
            run_locked(&settings(&p, Duration::ZERO, available, &|_| {}), &mut c)
        };
        assert_eq!(run(&get), Ok(3));
        assert!(readings.load(Ordering::SeqCst) > 2);
        let e = run(UNREADABLE).unwrap_err();
        assert!(e.contains("no vm_stat"), "{e}");
        // a test that cannot read it fails, and is not taken for one short of memory
        let e = Hold::Check(Mutex::default())
            .check_memory(&settings(&p, Duration::ZERO, UNREADABLE, &|_| {}), 0, false)
            .unwrap_err();
        assert!(e.contains("no vm_stat") && !short_path(&p).exists(), "{e}");
    }

    #[test]
    fn a_process_gets_one_turn_in_a_check() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        // what the process keeps from its first turn is missing at the second, or it is not
        for kept in [600_000_000, 0] {
            let available = AtomicU64::new(needed(1, 0));
            let get = || Ok(available.load(Ordering::SeqCst));
            let mut s = settings(&p, Duration::ZERO, &get, &|_| {});
            s.slots = 1;
            let lock = ProcessLock::new();
            assert!(lock.held.set(Ok(Hold::Check(Mutex::default()))).is_ok());
            let turn = lock.enter(&s, 0).unwrap();
            // a fixture load is part of the turn
            let hold = lock.held.get().unwrap().as_ref().unwrap();
            hold.check_memory(&s, 14_800_000_000, true).unwrap();
            available.fetch_sub(kept, Ordering::SeqCst);
            drop(turn);
            assert_eq!(lock.enter(&s, 0).unwrap_err(), SECOND_TURN);
            // the test's own failure: nothing is short, so the run goes on
            assert!(!short_path(&p).exists());
            // another process of the run is not affected
            drop(lock);
            available.store(needed(1, 0), Ordering::SeqCst);
            Hold::Check(Mutex::default())
                .check_memory(&s, 0, false)
                .unwrap();
        }
    }

    #[test]
    fn a_test_larger_than_the_run_takes_every_slot() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        let mut s = settings(&p, Duration::from_secs(60), PLENTY, &|_| {});
        s.slots = 1;
        let (large, small) = (Hold::Check(Mutex::default()), Hold::Check(Mutex::default()));
        large.check_memory(&s, SLOT + 1, false).unwrap();
        let e = small.check_memory(&s, 0, false).unwrap_err();
        assert!(e.contains("1 slots needed, 1 in this run"), "{e}");
        drop(large);
        small.check_memory(&s, 0, false).unwrap();
        let large = Hold::Check(Mutex::default());
        let e = large.check_memory(&s, SLOT + 1, false).unwrap_err();
        assert!(e.contains("budget exceeded"), "{e}");
        // more than any run has
        let e = Hold::Check(Mutex::default())
            .check_memory(&s, SLOTS * SLOT + 1, false)
            .unwrap_err();
        assert!(e.contains("a run has at most 3"), "{e}");
    }

    #[test]
    fn a_test_process_sees_only_the_slots_of_its_run() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("leo/gpu.lock");
        for (available, slots) in [(75_000_000_000, 1), (needed(3, 0), 2)] {
            let get = || Ok(available);
            let s = settings(&p, Duration::ZERO, &get, &|_| {});
            let mut child = child_cmd(d.path(), &format!("slots:{slots}"));
            child.env(AVAILABLE_ENV, available.to_string());
            assert_eq!(run_locked(&s, &mut child), Ok(0));
        }
    }

    #[test]
    fn a_refused_test_stops_the_run() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        let s = settings(&p, Duration::ZERO, PLENTY, &|_| {});
        let mut c = Command::new("sh");
        c.args([
            "-c",
            "echo 'memory short: why' >\"$1\"; exec sleep 60",
            "sh",
        ])
        .arg(short_path(&p));
        let t = Instant::now();
        let e = run_locked(&s, &mut c).unwrap_err();
        assert!(e.contains("memory short: why"), "{e}");
        assert!(t.elapsed() < Duration::from_secs(30));
        // the next run starts afresh
        assert_eq!(run_locked(&s, &mut Command::new("true")), Ok(0));
    }

    #[test]
    fn a_run_ends_once_with_its_command_gone_and_the_lock_held() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("gpu.lock");
        let (pid, refused) = (d.path().join("pid"), short_path(&p));
        let short = format!("echo 'memory short: why' >'{}'", refused.display());
        for (end, want) in [
            ("exit 0", Ok(0)),
            ("exit 101", Ok(101)),
            ("kill -9 $$", Ok(137)),
            // refused: stopped by the holder, or gone before it looked
            (
                &format!("{short}; exec sleep 60"),
                Err("memory short: why\n"),
            ),
            (&format!("{short}; exit 100"), Err("memory short: why\n")),
        ] {
            let ends = AtomicU64::new(0);
            let run_end = || {
                ends.fetch_add(1, Ordering::SeqCst);
                assert!(is_held(&p).unwrap(), "{end}");
                let pid = std::fs::read_to_string(&pid).unwrap();
                assert!(
                    !leo_paths::host::pid_alive(pid.trim().parse().unwrap()),
                    "{end}"
                );
            };
            let mut s = settings(&p, Duration::ZERO, PLENTY, &|_| {});
            s.run_end = &run_end;
            let mut c = Command::new("sh");
            c.args(["-c", &format!("echo $$ >'{}'; {end}", pid.display())]);
            assert_eq!(run_locked(&s, &mut c), want.map_err(String::from), "{end}");
            assert_eq!(ends.load(Ordering::SeqCst), 1, "{end}");
            assert!(!is_held(&p).unwrap(), "{end}");
        }
        // a run that never starts has nothing to end
        let mut s = settings(&p, Duration::ZERO, PLENTY, &|_| {});
        s.run_end = &|| panic!("no run");
        run_locked(&s, &mut Command::new(d.path().join("missing"))).unwrap_err();
        s.available = &|| Ok(0);
        run_locked(&s, &mut Command::new("true")).unwrap_err();
    }

    #[test]
    fn memory_that_drops_after_the_start_fails_the_test_at_once() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("leo/gpu.lock");
        let start = || Ok(needed(5, 0));
        let s = settings(&p, Duration::from_secs(60), &start, &|_| {});
        let out = d.path().join("stderr");
        let mut child = child_cmd(d.path(), "floor");
        child
            .env(AVAILABLE_ENV, (needed(3, 0) - 1).to_string())
            .stderr(File::create(&out).unwrap());
        let t = Instant::now();
        let e = run_locked(&s, &mut child).unwrap_err();
        assert!(e.contains("memory short"), "{e}");
        assert!(t.elapsed() < Duration::from_secs(30));
        let err = std::fs::read_to_string(&out).unwrap();
        assert!(
            err.contains("memory short (another process), not a slow test"),
            "{err}"
        );
        // the same for a fixture
        let low = || Ok(FLOOR_BYTES + SLOT - 1);
        let s = settings(&p, Duration::from_secs(60), &low, &|_| {});
        let e = Hold::Check(Mutex::default())
            .check_memory(&s, SLOT, true)
            .unwrap_err();
        assert!(e.contains("memory short"), "{e}");
    }

    #[test]
    fn context_gate_is_exclusive_bounded_and_reusable() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gate");
        let held = context_gate(&path, Duration::ZERO, None).unwrap();
        let error = context_gate(&path, Duration::ZERO, None).unwrap_err();
        assert!(error.contains("timed out"));
        drop(held);
        drop(context_gate(&path, Duration::ZERO, None).unwrap());
    }

    /// Runs the child `what` as nextest's test `crate::bin the::test` under a check hold on `state`, and returns its
    /// exit status, its stderr and the `(start, end)` of its recorded waits.
    fn gated_child(state: &Path, what: &str) -> (i32, String, Vec<(f64, f64)>) {
        let (waits, err) = (state.join("waits"), state.join("stderr"));
        let mut child = child_cmd(state, what);
        child
            .env(GATE_WAITS_ENV, &waits)
            .env("NEXTEST_BINARY_ID", "crate::bin")
            .env("NEXTEST_TEST_NAME", "the::test")
            .stderr(File::create(&err).unwrap());
        let p = state.join("leo/gpu.lock");
        let s = settings(&p, Duration::ZERO, PLENTY, &|_| {});
        let code = run_locked(&s, &mut child).unwrap();
        let waits = std::fs::read_to_string(&waits).unwrap_or_default();
        let waits = waits.lines().map(|line| {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(
                (&v["binary"], &v["test"]),
                (&"crate::bin".into(), &"the::test".into())
            );
            (v["start"].as_f64().unwrap(), v["end"].as_f64().unwrap())
        });
        (
            code,
            std::fs::read_to_string(&err).unwrap(),
            waits.collect(),
        )
    }

    #[test]
    fn a_slow_gate_holder_neither_fails_the_waiting_test_nor_hides_the_wait() {
        let d = tempfile::tempdir().unwrap();
        let gate = d.path().join("leo/gpu.lock.metal");
        let held = context_gate(&gate, Duration::ZERO, None).unwrap();
        let (code, err, waits) = std::thread::scope(|sc| {
            sc.spawn(|| {
                let t = Instant::now();
                while !d.path().join("prepared").exists() && t.elapsed() < GATE_WAIT {
                    sleep(Duration::from_millis(5));
                }
                sleep(Duration::from_millis(2100));
                drop(held);
            });
            gated_child(d.path(), "gate")
        });
        assert_eq!(code, 0, "{err}");
        assert_eq!(waits.len(), 1);
        // less than the hold: the child can be slow between `prepared` and its first try
        assert!(waits[0].1 - waits[0].0 > 1.5, "{waits:?}");
        // the gate was the child's then, under its test's name
        let holder = std::fs::read_to_string(&gate).unwrap();
        assert!(holder.trim_end().ends_with(" the::test"), "{holder}");
        // a free gate leaves no record
        std::fs::remove_file(d.path().join("waits")).unwrap();
        let (code, err, waits) = gated_child(d.path(), "gate-free");
        assert_eq!((code, waits.len()), (0, 0), "{err}");
    }

    #[test]
    fn a_gate_wait_past_the_bound_is_recorded_and_names_the_holder() {
        let d = tempfile::tempdir().unwrap();
        let gate = d.path().join("leo/gpu.lock.metal");
        let _held = context_gate(&gate, Duration::ZERO, None).unwrap();
        let (code, err, waits) = gated_child(d.path(), "gate-short");
        assert_ne!(code, 0);
        let holder = format!("held by pid {} {}", std::process::id(), holder_name());
        for part in [
            "timed out after ",
            &gate.to_string_lossy(),
            &holder,
            "not a slow test",
        ] {
            assert!(err.contains(part), "{part}: {err}");
        }
        let held = err
            .split("; another")
            .next()
            .unwrap()
            .rsplit(" for ")
            .next();
        let held: f64 = held.unwrap().strip_suffix(" s").unwrap().parse().unwrap();
        assert!(held > 0.05, "{err}");
        assert_eq!(waits.len(), 1);
        assert!(waits[0].1 - waits[0].0 > 0.099, "{waits:?}"); // 0.1 s, rounded in epoch seconds
    }

    /// Set for the children of these tests: what the child does.
    const CHILD: &str = "LEO_TEST_GPU_CHILD";

    /// The child (a no-op in a normal run): `hold:DIR:NAME` takes two tests' turns one after the other through the
    /// process-wide lock, checking that the lock stays held in between, and logs the start and end of each (ms since
    /// the epoch) in DIR/NAME. The memory tests' children use 8 GB: `floor` declares it for its turn, `fixture` loads it
    /// in a turn, `rank` without one, and `later` declares it for its second turn, once another process waits for the
    /// lock. `parent` passes a child's refusal on.
    #[test]
    fn child() {
        let Ok(v) = std::env::var(CHILD) else {
            return;
        };
        let now = || {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis()
        };
        if v == "peer-memory" {
            let s = process_settings();
            for msg in [
                preflight_check().unwrap_err(),
                memory_holder(&s),
                serial_memory(&s, 0, SLOT).unwrap_err(),
            ] {
                assert!(
                    msg.contains("leoctl status") && msg.contains("lock host"),
                    "{msg}"
                );
                assert!(
                    !msg.contains("no resident") && !msg.contains("stop it"),
                    "{msg}"
                );
            }
            return;
        }
        if v == "unleased-marker" {
            let err = lock_path(&process_settings()).unwrap_err();
            assert!(err.contains("is not trusted without a lease"), "{err}");
            return;
        }
        if v == "crash" {
            // A rank subprocess arrives here before (and without) taking its own turn.
            let opened = std::cell::Cell::new(0);
            init_context(|| || opened.set(opened.get() + 1));
            init_context(|| || opened.set(opened.get() + 1));
            assert_eq!(opened.get(), 1);
            assert!(PROCESS.held.get().is_none());
            assert_eq!(std::env::var(SLOTS_ENV).unwrap(), SLOTS.to_string());
            let _t = gpu_test_lock(0);
            assert!(matches!(PROCESS.held.get(), Some(Ok(Hold::Check(_)))));
            assert_eq!(
                check_context_lock(),
                Some(gpu_lock_path().with_extension("lock.metal"))
            );
            // Exit with no destructors, holding the reservation.
            std::process::exit(42);
        }
        if v == "gate" || v == "gate-free" {
            let gate = check_context_lock().unwrap();
            init_context(|| {
                // the slow part runs while another process has the gate, the rest once this one has it
                assert_eq!(is_held(&gate).unwrap(), v == "gate");
                let dir = gate.parent().unwrap().parent().unwrap();
                std::fs::write(dir.join("prepared"), "").unwrap();
                || {
                    assert!(
                        gpu_lock_holder(&gate).starts_with(&format!("pid {} ", std::process::id()))
                    )
                }
            });
            return;
        }
        if v == "gate-short" {
            let waits = PathBuf::from(std::env::var_os(GATE_WAITS_ENV).unwrap());
            let gate = check_context_lock().unwrap();
            context_gate(&gate, Duration::from_millis(100), Some(&waits))
                .unwrap_or_else(|e| panic!("{e}"));
            return;
        }
        if let Some(n) = v.strip_prefix("slots:") {
            let _t = gpu_test_lock(0);
            let s = process_settings();
            let holds: Vec<_> = (0..SLOTS)
                .map(|_| Hold::Check(Mutex::default()))
                .take_while(|h| h.check_memory(&s, 0, false).is_ok())
                .collect();
            // this process has one itself
            assert_eq!((holds.len() + 1).to_string(), n);
            return;
        }
        if let Some(simulated) = v.strip_prefix("simulated:") {
            let s = process_settings();
            assert_eq!(s.settle.is_zero(), simulated == "true");
            assert_eq!(read(&s).unwrap() == 43_500_000_000, simulated == "true");
            if simulated == "true" {
                assert!(preflight_check().unwrap_err().contains("needs 57.0 GB"));
            }
            return;
        }
        if v == "serial" {
            init_context(|| -> fn() { panic!("unexpected Metal gate outside the holder") });
            let _t = gpu_test_lock(0);
            assert!(matches!(PROCESS.held.get(), Some(Ok(Hold::Serial { .. }))));
            assert!(check_context_lock().is_none());
            return;
        }
        // a turn while there was plenty
        let first = || {
            let mut s = process_settings();
            s.available = PLENTY;
            PROCESS.enter(&s, 8_000_000_000).unwrap()
        };
        match &*v {
            "floor" => return drop(gpu_test_lock(8_000_000_000)),
            "rank" => return require_memory(8_000_000_000),
            "fixture" => {
                let _turn = first();
                return require_memory(8_000_000_000);
            }
            "later" => {
                drop(first());
                std::fs::write(gpu_lock_path().with_file_name("here"), "").unwrap();
                wait_for(&gpu_lock_path().with_file_name("go"));
                return drop(gpu_test_lock(8_000_000_000));
            }
            "parent" => {
                let _turn = first();
                refuse_memory("a rank's words");
            }
            _ => {}
        }
        let a: Vec<&str> = v.split(':').collect();
        let mut log = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(Path::new(a[1]).join(a[2]))
            .unwrap();
        for i in 0..2 {
            let t = gpu_test_lock(0);
            writeln!(log, "start {i} {}", now()).unwrap();
            if i == 1 {
                // the first test's turn is over, the lock is still held (a probe of ours would take it otherwise)
                assert!(is_held(&gpu_lock_path()).unwrap());
            }
            sleep(Duration::from_millis(250));
            writeln!(log, "end {i} {}", now()).unwrap();
            drop(t);
        }
    }

    fn child_cmd(state: &Path, what: &str) -> Command {
        let mut c = Command::new(std::env::current_exe().unwrap());
        c.args(["--exact", "test_gpu::tests::child"])
            .env("RUST_TEST_NOCAPTURE", "1")
            .env(CHILD, what)
            .env_remove(REFUSAL_ENV)
            .env("XDG_STATE_HOME", state)
            .env_remove(crate::GPU_LOCK_ENV)
            .env_remove(CHECK_FD)
            .env_remove(SLOTS_ENV)
            .env_remove(crate::LEASE_ENV)
            .env_remove(AVAILABLE_ENV)
            .env_remove(TIMEOUT_ENV)
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        c
    }

    #[test]
    fn a_gpu_marker_without_a_lease_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let out = child_cmd(d.path(), "unleased-marker")
            .env(crate::GPU_LOCK_ENV, crate::GPU_LOCK_HELD)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    #[test]
    fn processes_never_overlap_and_the_second_says_it_waits() {
        let d = tempfile::tempdir().unwrap();
        let what = |n: &str| format!("hold:{}:{n}", d.path().display());
        let a = child_cmd(d.path(), &what("a")).spawn().unwrap();
        // the first one has its first turn before the second starts
        let t = Instant::now();
        while !std::fs::read_to_string(d.path().join("a")).is_ok_and(|s| s.contains("start 0")) {
            assert!(
                t.elapsed() < Duration::from_secs(60),
                "child a took no lock"
            );
            sleep(Duration::from_millis(20));
        }
        let b = child_cmd(d.path(), &what("b")).spawn().unwrap();
        let (a, b) = (a.wait_with_output().unwrap(), b.wait_with_output().unwrap());
        let (ea, eb) = (
            String::from_utf8_lossy(&a.stderr),
            String::from_utf8_lossy(&b.stderr),
        );
        assert!(a.status.success(), "{ea}");
        assert!(b.status.success(), "{eb}");
        assert!(!ea.contains("waiting for GPU tests"), "{ea}");
        assert!(eb.contains("waiting for GPU tests ("), "{eb}");
        assert!(eb.contains("held by pid "), "{eb}");
        let times = |n: &str| -> Vec<(String, u128)> {
            std::fs::read_to_string(d.path().join(n))
                .unwrap()
                .lines()
                .map(|l| {
                    let f: Vec<&str> = l.split(' ').collect();
                    (f[0].to_string(), f[2].parse().unwrap())
                })
                .collect()
        };
        let (ta, tb) = (times("a"), times("b"));
        let end_a = ta
            .iter()
            .filter(|e| e.0 == "end")
            .map(|e| e.1)
            .max()
            .unwrap();
        let start_b = tb
            .iter()
            .filter(|e| e.0 == "start")
            .map(|e| e.1)
            .min()
            .unwrap();
        assert!(
            start_b >= end_a,
            "b started at {start_b} ms, before a ended at {end_a} ms"
        );
    }

    /// The bound on what these tests wait for; a refused child ends long before its lock timeout, an hour.
    const PROMPT: Duration = Duration::from_secs(30);

    fn wait_for(file: &Path) {
        let t = Instant::now();
        while !file.exists() {
            assert!(t.elapsed() < PROMPT, "no {}", file.display());
            sleep(Duration::from_millis(5));
        }
    }

    /// A child of the memory tests: its stderr, without what libtest captures, in `<state>/stderr`, its refusal in
    /// `<state>/refusal`.
    fn memory_cmd(state: &Path, what: &str, available: u64) -> Command {
        let mut c = child_cmd(state, what);
        c.env_remove("RUST_TEST_NOCAPTURE")
            .env(AVAILABLE_ENV, available.to_string())
            .env(REFUSAL_ENV, state.join("refusal"))
            .stderr(File::create(state.join("stderr")).unwrap());
        c
    }

    /// Runs that child to its end, which must be prompt: its exit status, its proven refusal and its stderr.
    fn memory_child(
        state: &Path,
        what: &str,
        available: u64,
    ) -> (ExitStatus, Option<String>, String) {
        let mut child = memory_cmd(state, what, available).spawn().unwrap();
        let t = Instant::now();
        while child.try_wait().unwrap().is_none() && t.elapsed() < PROMPT {
            sleep(Duration::from_millis(5));
        }
        let _ = child.kill(); // one that still waits
        let status = child.wait().unwrap();
        let why = memory_refusal(&state.join("refusal"), child.id(), status);
        let err = std::fs::read_to_string(state.join("stderr")).unwrap();
        (status, why, err)
    }

    #[test]
    fn low_memory_gives_a_test_up_at_once_and_frees_the_lock() {
        for what in ["floor", "fixture", "rank"] {
            let d = tempfile::tempdir().unwrap();
            // exactly enough: it runs
            let (status, _, err) = memory_child(d.path(), what, 32_000_000_000);
            assert!(status.success(), "{what}: {err}");
            assert!(!d.path().join("refusal").exists(), "{what}");
            let (status, why, err) = memory_child(d.path(), what, 30_000_000_000);
            assert_eq!(status.code(), Some(75), "{what}: {status} {err}");
            let why = why.unwrap();
            assert!(
                why.contains("30.0 GB available, needs 32.0 GB (declared 8.0 GB + floor 24.0 GB)"),
                "{why}"
            );
            // libtest captured nothing of it
            assert!(
                err.contains("test_gpu::tests::child: not run") && err.contains(&why),
                "{err}"
            );
            assert!(!is_held(&d.path().join("leo/gpu.lock")).unwrap(), "{what}");
        }
    }

    #[test]
    fn a_later_refusal_lets_the_waiting_process_in() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("leo/gpu.lock");
        std::thread::scope(|sc| {
            let child = sc.spawn(|| memory_child(d.path(), "later", 30_000_000_000));
            wait_for(&p.with_file_name("here"));
            // the child asks for its second turn once this process says that it waits
            let waits = |_: &str| std::fs::write(p.with_file_name("go"), "").unwrap();
            let next = ProcessLock::new();
            drop(
                next.enter(&settings(&p, PROMPT, PLENTY, &waits), 0)
                    .unwrap(),
            );
            let (status, why, err) = child.join().unwrap();
            assert!(why.is_some(), "{status} {err}");
        });
    }

    #[test]
    fn only_the_whole_record_of_the_process_proves_a_refusal() {
        let d = tempfile::tempdir().unwrap();
        let file = d.path().join("refusal");
        let exit = |code: i32| ExitStatus::from_raw(code << 8);
        assert_eq!(memory_refusal(&file, 7, exit(75)), None);
        let record = r#"{"pid":7,"why":"short"}"#;
        std::fs::write(&file, record).unwrap();
        assert_eq!(memory_refusal(&file, 7, exit(75)).unwrap(), "short");
        assert_eq!(memory_refusal(&file, 8, exit(75)), None);
        for status in [exit(0), exit(101), ExitStatus::from_raw(libc::SIGKILL)] {
            assert_eq!(memory_refusal(&file, 7, status), None);
        }
        // a refused process leaves a file that is there already, and has no proof then
        let (status, why, err) = memory_child(d.path(), "floor", 0);
        assert_eq!((status.code(), why), (Some(75), None));
        assert!(err.contains("record the refusal in "), "{err}");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), record);
        for bad in ["", &record[..15], r#"{"pid":7,"why":""}"#] {
            std::fs::write(&file, bad).unwrap();
            assert_eq!(memory_refusal(&file, 7, exit(75)), None, "{bad}");
        }
    }

    #[test]
    fn under_a_check_a_childs_refusal_stops_the_run_through_its_parent() {
        // each run has its own state dir, so its own lock
        let run = |what: &str, available: u64| {
            let d = tempfile::tempdir().unwrap();
            let p = d.path().join("leo/gpu.lock");
            let s = settings(&p, Duration::ZERO, PLENTY, &|_| {});
            let r = run_locked(&s, &mut memory_cmd(d.path(), what, available));
            let recorded = d.path().join("refusal").exists();
            (r, recorded, short_path(&p).exists())
        };
        // the child has no turn: it only records and exits
        assert_eq!(run("rank", 30_000_000_000), (Ok(75), true, false));
        // its parent has one: the test fails, and the run stops
        let why = "memory short (another process), not a slow test: a rank's words";
        assert_eq!(run("parent", u64::MAX), (Err(why.into()), false, true));
    }
}
