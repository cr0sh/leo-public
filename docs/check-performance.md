# Check performance and the two-host GPU stage

The routine check can distribute independent GPU tests (§1); the long check uses libtest chunks (§4).
Both require cargo-nextest (`cargo install cargo-nextest --locked`); `nextest-version` in `.config/nextest.toml`
requires at least 0.9.152. Both scripts diagnose a missing runner. The peer needs neither Cargo nor a compiler.

## 1. What the check does now

`tools/check.sh` first takes the single-flight lock `check.lock` exclusively (`tools/check-lock.pl`: one full check at
a time per host; another is refused at once, or queued with `LEO_CHECK_WAIT=1`), then the timed-run lock shared.
After formatting, `tools/check-run.sh` starts `tools/check-tools.py`, which discovers the Python tool tests once.
It runs the tests with tight response-time assertions (including the lock wake-ups) before starting any build work.
The check then runs two things in parallel under both locks:

- The rest of the tool tests. They start concurrent processes and cannot run beside a timed run.
- The production dependency feature gate, leoctl unit tests without the test feature, clippy (production and workspace)
  and a test build, in order. Cargo commands share the build directory lock. The production checks need a different
  feature set from the workspace tests.

The Python worker stops at the first failure. If either side fails, the check stops the other and waits for
cleanup. The Python worker can finish the current case so its cleanup runs even for children in other sessions.
After 45 s the check names the active case and kills the worker's process group. This is a cancellation limit,
not a timeout on a running test. If the check shell itself dies, `tools/check-session.pl` detects the lost parent
and stops its group without waiting for a shell trap.

Only after both sides pass does the check verify CPU dependencies, audit the GPU group's executables (§4, "Audit";
a finding fails the check) and prepare fixtures (§3). The build saves
`cargo nextest list --workspace --locked --list-type binaries-only --message-format json` and
`cargo metadata --locked --format-version 1` under `<target>/nextest/check/`.
Here `<target>` is `${CARGO_TARGET_DIR:-target}`; the routine check sets nextest's store there explicitly.
A second `nextest list` on those metadata saves the workspace test list. The **test phase** starts with
`cargo test --workspace --doc --locked` (nextest does not run doctests), then runs two filtered nextest groups
in parallel, one process per test, reusing `--cargo-metadata` and `--binaries-metadata` without rebuilding:

- CPU: packages in the script's CPU list, profile `check-cpu`, using the original executable paths. These tests
  can run while the GPU group waits for admission or warms up.
- GPU: the complement, profile `check`. `leo-check gpu-lock` waits for the GPU, chooses the number of slots from
  the available memory ("Admission" below), stages the GPU executables and runs `warm-test-gpu` synchronously
  before starting this group's nextest process with `--test-threads` set to the slots.

**Routine split.** With weights resident on both hosts and throttling confirmed off, the build host can reserve part of the GPU group for
the peer: in each three consecutive names of the selected `leo-model` library tests in sorted order, the first
two go there. This balances the work rather than the number of tests and needs only one test executable on the
peer. All other tests stay here. Without weights the build host can often use three slots; keep that run local.
To force a local check set `LEO_CHECK_REMOTE=0`; creating `<state>/check-local` on the build host also overrides
`LEO_CHECK_REMOTE=1` for automatic checks until the file is removed.
Throttling or an unknown throttle state keeps the check local. The supervisor gives setup **90 s** in total,
concurrent with local testing. If setup stalls it stops that group and sends the selection back here; admission
cannot start once the supervisor has taken the setup decision. The timed lock still covers local testing.

Peer preparation overlaps the local tests. It uses the verified staging area and fixture links of §4, including
the same install, executable and environment checks. The peer runs the staged nextest with this build's metadata,
not another build. Each host chooses its own slots, warms its caches and enforces its own memory floor. The
peer's JUnit and gate waits cover exactly the reserved selection; the timeout cap covers both hosts and CPU
together. Eligible retries run here. No epoch, unknown readiness, nesting under a lease, a busy peer, insufficient
memory before launch or a staging failure means this host runs the reserved selection too. Memory refusal during
the tests is a failure, not permission to move them.

The running check tries one scoped peer grant without waiting, not the long check's 60 s queue. If the first
ticket waiting for the peer is timed-exclusive, it already waits for this check's shared timed lock; neither it
nor those behind it can take the peer first. Only in that case may the check pass a conflict (docs/leases.md §10).
The decision is made with the GPU in hand, before publishing the grant. If the timed waiter then leaves, a
newly eligible peer request may wait out **this share**, not the rest of the check. The check does not renew or
retry the grant. The peer runner has 240 s, the granted command 300 s plus 10 s termination grace. A separate
supervisor caps the entire peer attempt, including setup and stop confirmation, at **540 s**; reaching the cap
fails the check without replay. The check never reacquires the timed gate and holds timed shared through settlement.
A share using more than 180 s of the 240 s runner limit is flagged in the summary. Unlike a lost connection
or the long check's chunk deadline (§4), the routine runner reaching its own deadline fails the check: a hung
run may already have failed a test. Inspect the peer log. Only if no test failed, run the check once more;
if it happens again, disable the split and report it.
A lost share with no delivered result can run here only after an independent stop confirms the fence
and the exit of the runner and its descendants, including nextest's separate process groups. The stop command
has 60 s. A failed or malformed result or an unconfirmed stop fails the check. After a crash or disconnect a
surviving test's inherited lease still excludes timed work **using the peer**; it cannot hold a timed descriptor
on the build host, so timed work confined to the build host may then overlap it.

Metal shader cache hits depend on the executable directory. On the build host `tools/check-stage.py` puts the warm-up and GPU test
executables side by side in `<state>/check-bin/`, stable across worktrees. Each run replaces each file atomically
with a fresh APFS clone under the GPU lock, first removing temporary directories left by interrupted staging
without following symlinks. Only GPU test `binary-path` entries change; the CPU executables, package working
directories, non-test binaries and test selection are unchanged. On the peer the verified executables already
share one stable directory, `<cache>/leo/check/bin/`.

The summary includes stage and whole-check seconds, lock waits, `leoctl quiet status`'s throttle line and the holder's
lowest available memory (50 ms samples). `timed-run lock held` measures the check under the lock, excluding both
queues. `tools tests, quiet` is the initial part without Cargo, unrelated to the power policy. `tools tests` is
the parallel part; `wait for tools tests` is the portion of it left after Cargo finishes. Do not add overlapping
times. `tools/nextest-report.py` reconciles `<target>/nextest/<profile>/junit.xml` (the reserved selection
in `check-peer/check/`, even when recovered locally) against each group's exact share of the workspace list.
Missing, duplicate or unexpected results fail the check. It prints distinct counts and each invocation's span
and sum separately, so it never subtracts clocks on different hosts. It lists the waits for the Metal
cache gate (§3), the slowest 15 and all failures. A test's reported time is its own: its waits for the gate are
subtracted and shown beside it. Even a passing result over 5 s of its own time does not pass.

**Timeouts.** CPU starvation by other work can consume a test's wall clock. Only a single `test timeout`
failure with both streams captured and nonempty stdout qualifies for another attempt. Ordinary progress is fine;
panic, assertion, error, signal, abort, memory, slot or truncation markers in JUnit messages or output (including
child output) make it a failure, not a retry. A nondeterministic exactness failure is evidence, even when the
parent subsequently hangs.

**Own time.** Another process causes a wait for the Metal cache gate, so the wait is not part of the 5 s. nextest can't
pause its clock. Its GPU profiles therefore kill a test only at 15 s: 5 s plus the longest allowed wait (10 s). Each
wait appends a line to `<target>/nextest/check/metal-gate-waits` (`check-retry` for the retry), and the report subtracts
the union of a test's waits (children can wait at the same time) from its JUnit time. A GPU test that passes with
more than 5 s of its own time is a timeout, like one that nextest killed: it counts towards the cap and gets the same
single retry, whatever its output holds, because it ran all its assertions. A failed test stays a failure. A malformed
line or an unknown test fails the check. A GPU test that hangs now takes 15 s to be killed. The CPU group has no such
waits, and nextest still enforces its 5 s.

All first-pass timeouts count towards the cap, including those with failure markers or missing output. If
more than ten tests time out across both groups, the check reports overload and retries none. Otherwise,
after both groups finish, the script retries only the eligible cases by exact binary and test name once under
the same 5 s ceiling, slots and memory rules. GPU retries reacquire the lock and restage without another
warm-up. A second timeout fails. The summary lists both times under `timeout retried`.

**Profiles.** `default` uses 12 threads, no fail-fast, zero nextest retries, a 100 ms leak timeout (failure) and
JUnit with failure output. `slow-timeout` starts termination at 5 s (1 s grace); startup and loading count.
`check`, `check-cpu`, `check-retry` and `check-cpu-retry` inherit the gate with separate report directories; the two
GPU ones, `check` and `check-retry`, change `slow-timeout` to 15 s (above).
`long` changes the slow timeout to ten 60 s periods; only CPU long tests use it. `threads-required` charges
scheduler capacity, not threads spawned by a test:

- Outside the script's CPU list, even a new package goes in group `gpu` (three threads). `leo-mlx::memory`
  and `::two_rank_step_batch` / `::two_rank_prefill` take all three for isolated memory measurements and multi-rank
  work, respectively.
  So does `leo-mlx::moe_nax` to avoid contention during Metal compilation and weight generation.
- The exhaustive `leo-lock` unit tests in `epoch_tests` and `segment_tests` each take two CPU threads to limit
  concurrency.

**Admission.** The group is not a lock. The holder takes the usual exclusive GPU test lock (nested under acquire),
then reads the available memory and chooses the run's slots, 32 GB each:

| Available at the start | GPU tests | Each test starts at |
|---|---|---:|
| 185 GB or more | three slots | 121 GB |
| 121 to 185 GB | two slots | 89 GB |
| 57 to 121 GB | one slot | 57 GB |
| below 57 GB | not run: `gpu-lock` exits 75 and names the resident segment, if any | |

With fewer than three slots the phase takes longer; the holder prints the slots, the memory and the resident segment.

**What a test needs.** A test starts only when every slot of the run, or its declared peak if that is larger, is
available above the 24 GB floor and a 1 GB margin. The tests beside it may hold slots whose memory they have not taken
yet. So whichever starts last still finds enough for all of them. A run therefore starts with 2 n - 1 slots available:
when the last of n tests starts, the other n - 1 may already use theirs. The margin covers counters that are not read
at the same instant and a little growth of other processes; the floor is for the rest. A small declaration does not
lower the need, because declarations can be wrong. A fixture load inside a test needs only its own bytes above the
floor, in one reading.

**One turn per process.** Every start needs its whole slot available. What a process kept from an earlier turn would
be charged twice at the next one: missing from the available memory and part of the slot. So the check gives each
test process one turn, and a second `gpu_lock()` or `gpu_lock_for()` in it fails the test with `a second GPU turn in
one process`, however much memory is available. Make each case a test of its own, or hold one turn around all of
them; a helper that takes the turn can be called once per test. Focused runs and long tests may take several turns:
outside the check a start needs only its declared bytes above the floor.

**What a slot covers.** Measured on 2026-12-23 over nearly all routine GPU tests (the kernel's lifetime peak
footprint, mapped files not included): a leo-model DSpark test takes up to 7.9 GB private, maps both model fixtures
(21.5 GB) and has a 0.3 GB executable, together 29.7 GB. The leo-rank tests that copy the draft take 13.9 GB private
and map the reduced model, 27.6 GB. The largest fall of available memory seen during one test was 29.3 GB.
`a_slot_holds_the_largest_tests` in `crates/leo-model/src/fixtures.rs` fails when the fixtures outgrow the slot; when
a test's private memory grows, measure it again.

| Slots | Lowest available, estimated from those parts | If every test fills its slot |
|---:|---:|---:|
| 1 | 27.3 GB | 25 GB |
| 2 | 45.1 GB | 25 GB |
| 3 | 62.9 GB | 25 GB |

Memory that other processes take after the last start comes off these estimates. The rule does not stop a test that
takes more than its slots, and does not promise that the kernel never compresses idle memory: below a certain amount
of file cache it takes anonymous pages first.

**The reading and the give-back.** The count includes only the *inactive* file cache, but every use of the mapped
fixtures on the GPU puts their pages on the active list, though they stay as reclaimable as before. Left there, they
would be charged twice: missing from the count and part of the slot. So a start that finds too little memory gives
them back first (`crates/leo-lock/src/give_back.rs`): `madvise(MADV_DONTNEED)` on a fresh mapping moves the cached
pages of the two model fixtures to the inactive list. They stay in memory with their contents, also for a process that
uses them, and pages wired for a running test are skipped. Then it reads again, every 20 ms for at most 1 s, because
the last test's memory is wired until up to 0.2 s after its exit. Measured on 2026-12-23 beside a full-size segment:
58.4 GB available after the warm-up, 79.7 GB after the give-back. The next test that maps both files takes most of the
gain back, so each short start does it anew.

**At the end of a run.** The holder does the same once more when its command has exited, whether the tests passed, failed
or were stopped by a refusal, before it releases the GPU lock: the next holder, or a service already running, then finds
the memory counted.
The retry group is a run of its own. This is one pass over the same two directories on the host that ran the tests,
without a reading or a wait. It stops at a signal or after 0.5 s, checked between files and every GiB; that
bounds the work, not a system call that hangs. It prints one line on stderr, also when it could not do everything:

```text
GPU test fixtures: gave back 2 files (21.5 GB) in N s
```

The line counts the files covered, not the pages moved: the kernel skips pages that are still wired. Whatever happens in
it, the run's result and exit code stay. Focused runs and the long check do it too (§4, §8). A run whose holder is
killed gives nothing back, and nothing watches for that; the next run's end, or a short start, does it then.

The inactive count comes from `/usr/bin/vm_stat`. `host_statistics64` gives other programs a copy up to 1 s old, which
was off by more than 20 GB in either direction during checks that day. When `vm_stat` fails the test fails; the old
copy never replaces it. After a macOS update, check both effects again.

When any test is refused for memory, the holder stops the GPU group and exits 75 with the numbers, the segment and how
to release it: the check could no longer pass. Tests in flight then show as ended by SIGTERM and the summary of
`tools/nextest-report.py` is skipped, so look for an earlier failure in nextest's own output.

DSpark's two-rank test declares the peak of both ranks and the fixture bytes they map. The ranks compare only with
each other, so the test repeats weights: the target's layers take turns with the tensors of layers 0 and 1, and the
draft's three stages share stage 0's (`Weights::reduced_repeated` and `draft_repeated` in
`crates/leo-model/src/fixtures.rs`). Every layer, stage and expert still runs, and the mapped bytes fall from 13.42 +
8.05 GB to 3.57 + 2.82 GB. Measured on the build host, unthrottled, other work on the host: `proc_pid_rusage` physical
footprints of the parent and both ranks, summed every 3 ms or so, plus the mapped bytes counted once. Each declaration
adds 15 % and rounds up.

| Test, date | Runs | Footprints' peak, GB | With the files, GB | Declared, GB |
|---|---:|---:|---:|---:|
| `dspark::tests::two_rank::two_rank_step_batch`, 2026-12-23, beside a full-size segment | 6 | 12.89-12.94 | 19.3 | 23 |
| the same with every layer's own weights, 2026-12-22, no segment | 4 | 12.88-12.89 | 34.4 | 40 |
| `dspark::tests::two_rank::two_rank_step_batch_long`, 2026-12-23, beside a full-size segment | 3 | 15.16-15.26 (at most 15.49 as the sum of each process's own peak) | 21.9 | 26 |
| the same with every layer's own weights, 2026-12-22, no segment | 3 | 15.39-15.50 (at most 15.80 as the sum of each process's own peak) | 37.3 | 43 |
| `dspark::tests::two_rank::two_rank_step_batch_full_windows` (long), 2026-12-24, host-a | 3 | 15.8-15.9 (the sum of both ranks' own peaks, from `footprint`, without the parent) | 22.3 | 26 |
| the same since its seventh request has 1,100 tokens instead of 900, 2026-12-25, host-b | 2 | 15.3-15.5 (measured the same way; 14.9-15.0 with 900 in turns with them) | 21.9 | 26 |
| `prefill::engram::split::tests::two_rank_prefill` (the target alone, 3.57 GB mapped), 2026-12-23, host-a | 3 | at most 4.77-4.78 as the sum of each process's own peak | 8.4 | 10 |
| `dspark::tests::two_rank::two_rank_crossing` (long; no draft), 2026-12-23 | 2 | 12.8-13.2 (the sum of both ranks' own peaks, from `footprint`, without the parent) | 16.8 | 20 |

In the six short runs the available memory fell from 50.4-59.1 GB to 43.4-45.3 GB at the lowest and was back at
56.3-59.1 GB five seconds after the exit.

Each GPU process proves the descriptor inherited through nextest holds the expected exclusive flock. Under that hold
alone, one flock per slot beside the lock is a reservation. Round peak plus fixture declarations up to whole slots,
minimum one even without a declared peak; set `threads-required` to match. A test that needs more slots than the run
has runs alone (nextest caps its `threads-required` at `--test-threads`) and reserves every slot. The kernel frees
reservations on exit, even SIGKILL. Inside the clock, insufficient slots fail immediately, and a shortage of memory
(`memory short (another process), not a slow test`) after the give-back above, for instance when another process took
the memory after the start. Plain cargo test, focused runs and long GPU tests remain serial per host (docs/ops.md §3).

Measured beside a full-size segment on host-b, unthrottled, two runs on 2026-12-23 with these rules and one slot:
78.2 and 80.4 GB available at the start, 49.8 and 50.2 GB at the lowest (50 ms samples). All 997 GPU tests passed in
each, none refused or retried. The GPU phase took 332 and 277 s; a run with three slots and no segment took 114 s on
2026-12-22. By the kernel's page counts, sampled every 24 ms, 3 and 33 starts gave the fixtures back (estimated: a
process does not report it), available memory was 66 to 83 GB afterwards, each waited about 0.2 s at most (estimated),
and nothing was compressed. A start near 65 GB has not been measured.

**No wait for anyone's memory.** The check holds the timed-run lock shared throughout and the GPU lock during the GPU
group. A run that attaches to a resident segment needs one or both, and the segment may stay until that run is done.
If the check waited for the memory, each could wait for the other. It never does: the second above only covers the
check's own last test and its fixtures, which need nobody's action. After it the check either runs with what is
available or exits and releases its locks. All it waits for is locks, in the order check, timed, GPU. A holder of the
GPU lock took any timed-run lock it needs first, so it never waits for the check's.

A `leoctl hold` cannot take the memory during a run: its admission needs the timed-run lock exclusively and waits for
the check.

**Why at most three?** Unthrottled, 2026-12-22: dispatch of 894 previously sub-5 s GPU tests with warm mapped weights
and token map, not the full suite. Concurrent builds; three-process wall adds two grants after a binary was
replaced during launch, four-process wall is one grant. A fourth process saved 11 s but put 65% more tests over 5 s.

| Processes | Wall s | Lowest available GB | Peak wired GB | Over 5 s |
|---:|---:|---:|---:|---:|
| 3 | 177.6 | 147.9 | 69.5 | 20 |
| 4 | 166.7 | 124.0 | 88.3 | 33 |

Saturated GPU compute slowed about 2.2× at three and 3.1× at four versus alone in a separate concurrency sweep
that day (median time per process for 160 warmed 4096² fp16 matmuls). Aim for **≤1.7 s alone** for a
model-running test: expect roughly twice that beside two others and more on a loaded host. No fixed margin
rules out a timeout under contention.

## 2. Measured baseline and contention (2026-12-12)

Historical cargo-test runner, superseded by §1. These are not nextest timings.

| Measurement | Result | Condition |
|---|---|---|
| Full check before the changes | about 1,000 s | warm, uncontended |
| of which `leo_model` unit tests | 651 s | |
| of which rank `dspark` test | 134 s | |
| of which `interleave` / `moe_nax` | 42 s / 36 s | |
| CPU-only process tests | about 62 s | |
| Fresh worktree: fmt / clippy / test build | 1 s / 18 s / 48 s | warm compiler cache |
| First wait for the timed-run lock | 114 s | another check or run held it |
| Profiled test stage | 1,978 s wall | contended: about 956 s waiting for another GPU test process |
| Revised check | 1,843 s wall | contended; about 70 s of CPU tests overlapped |

The last two rows are **not** like-for-like with the baseline: the machine was shared, and that run did not record GPU
wait and occupancy separately. The next row is the final check with the timing summary:

| Final check (2026-12-12, GPU throttled to 80 W in quiet hours, uncontended) | Result |
|---|---|
| Timed-lock wait | 0 s |
| fmt / clippy / build | 1 s / 6 s / 0 s |
| GPU group (wall) | 930 s |
| CPU group (overlapped with the GPU group) | 90 s |
| `leo_model` test binary | 628.5 s |
| GPU-lock or memory waits printed | none |

It is throttled, so it is not comparable with the unthrottled baseline either. There is therefore **no valid
unthrottled speedup claim**. A fair comparison needs a warm resident and a fresh worktree, no other GPU test process,
outside quiet hours, with the timing summary above.

Within the 651 s model run the sampled-distribution tests cost about 204 s. The full seed sets now run in §4.

## 3. Fixtures and GPU warm-up

`prepare-test-fixtures` builds immutable derived files on CPU under
`${XDG_CACHE_HOME:-~/.cache}/leo/test-fixtures/<kind>/<sha256>`. Kinds are `reduced`, `draft`, `token-map` and
`successors`, and
`bundle/<bundle kind>/<bundle sha256>/<file>` for each large reference bundle file. Each such directory's `.lock`
serializes publication by rename, opening a reader and
pruning. On lookup, remove older entries only when an exclusive flock succeeds immediately. A mapping retains
a shared flock until its last external MLX array is gone; a later lookup can prune a busy entry. Never edit
a published file in place. The sources are still required. The three data files total about 21.5 GB on disk (the sum of
the sizes below, in decimal file lengths; active older generations can add to that); the bundle entries are empty.

- Aligned reduced model (13.42 GB) and test draft (8.05 GB): manifest hash including paths and offsets, plus
  each source's device, inode, length, mtime and ctime through symlinks. Mapping avoids repeated copies without
  discounting memory reservations. The token map (0.75 MB) keys on tokenizer bytes, `decode/engram.rs` and Cargo.lock.
- `successors` (33 MB): the draft shortlist's table for the test draft (docs/dspark.md section 5), keyed on its Markov
  weights. The GPU computes it, 1.6 s, so `prepare-test-fixtures` leaves it out: `warm-test-gpu` builds it, or the first
  test that needs it.
- Reference bundles: a test opens one with `leo_model::fixtures::bundle(kind)`, which checks `MANIFEST.sha256`
  against the pin in `tests/refs.lock`, and gets a path only from `file(rel)`, after that file's content matched the
  manifest. A loader that takes a whole directory gets it from `verified_dir()`, after every listed file did. Anything
  unlisted, missing or changed fails the test. Files below 4 MiB are hashed each time one is taken; larger ones (up
  to 4.5 GB) once per device, inode, length, mtime and ctime, recorded as the empty entry above. The fixture stage
  hashes the large files ahead of the tests.
- Separately, the MLX shim now copies evaluated contiguous array bytes in bulk instead of pushing one byte at
  a time across the Rust boundary. Comparisons still see the same bytes.

`warm-test-gpu --workers "$LEO_GPU_SLOTS"` starts one worker per slot. Concurrent processes can open different
Metal library and pipeline cache files. Each worker opens its caches, waits for the others, then exercises MoE
NAX, reduced prefill, DSpark activation, draft and verification, the single-stream verification probe's widths and
MoE row widths, and last the server's load step (`leo_model::served::build`): the routine tests
`dspark::tests::pipelines::calls_build_nothing_after_the_load` and `prefill::pipelines::prefills_build_nothing_after_the_load`
build its kernels (508 with a draft and its shortlist), some 4 s when none is cached. For the shortlist the worker takes
the `successors` fixture above.
Workers finish before GPU nextest starts. Warm-up counts in the test phase, not against an individual test.

On 2026-12-22, `lsof` showed three sets of cache files in use; system logs showed two invalidations after
concurrent first opens failed to lock a cache file. Under the proven GPU hold, `leo_lock::test_gpu::init_context`
serializes the first launch with `<state>/gpu.lock.metal`: `leo_mlx_sys::shim::open_test_context` evaluates a
tiny kernel once per process, then the lock is released. This includes direct shim tests and both socket-test
children, which verify the inherited descriptor and use their parent's memory reservation. Model runs remain parallel.

Only that kernel runs inside the gate. `open_test_context` first creates the device, which loads the embedded 230 MB
metallib, before the gate and in parallel with other processes. That is the slow part: staging makes a fresh clone of
each executable, and its first process must read those pages again. Until 2026-12-22 the `leo-mlx-sys` tests and the
children of the two-rank tests did it inside the gate. In a failed check that day (system log) the former held it for
0.6 to 1.0 s each, one after another, and two waiting tests ran into the limit of then 2 s. Measured the same day on
host-b with one test executable, medians of 5 rounds:

| Load | Device and metallib, fresh clone | The same clone again | Tiny kernel, fresh clone |
|---|---:|---:|---:|
| none | 0.27 s | 0.09 s | 0.01 s |
| 12 disk-sync writers | 0.30 s | 0.09 s | 0.14 s |
| 20 processes touching new memory | 3.39 s | 0.12 s | 0.03 s |
| both, 12 disk readers and 30 CPU loops | 0.96 s | 0.13 s | 0.14 s |

CPU load alone changed nothing (0.26 s with 60 CPU loops). That the check's own CPU tests and fixture mapping put the
disk and memory load on the failed run is an assumption. The six gated `leo-mlx-sys` tests, three at a time from fresh
clones under the last three loads, failed at the gate in 22 of 78 runs with the old order and limit and in none of 78
now (the two alternating, 13 rounds each); the longest wait is now 0.46 s. A slow page-in still counts as the test's own
time: with the memory load alone a run now took up to 5.4 s.

The gate still does its job: those rounds and 10 more without disk or memory load logged no cache invalidation. One
shows up in the system log as `flock unexpectedly failed with EAGAIN` and `Invalidating cache` from
`libCoreFSCache`. `list file already locked` appears in normal runs too; none of these lines came with an
invalidation in the rounds.

A process waits for the gate for at most 10 s, then fails naming the holder and how long it has had the gate, which
tells one hung process from many short holds. `gpu.lock.metal` holds the pid, executable and nextest test of the last
process that took it, and its modification time is when. The wait is not the test's own time (§1).

The executable directory matters: on 2026-12-22 identical APFS clones of the odd-K test executable caused
zero Metal compiles beside the warm-up and 55 in a separate test directory. Cargo's directories vary by
worktree, hence the fixed directory in §1. This is observed behaviour, not a documented cache key.
Warm-up reduces, but does **not** eliminate, compilation on test clocks. In three successive warm trials
that day, Metal compiler requests during tests fell from 767 to 375 to 221 (system compiler service logs).
New source, specializations such as ragged index layouts, eviction or a changed toolchain can still cause
misses. A previously unseen specialization can push a test over 5 s even with warm-up.

## 4. Long check and two-host GPU stage

`tools/check-long.sh` runs exactly the workspace's `#[ignore = "check-long: <reason>"]` tests. Use
`python3 tools/check-long-filter.py libtest` to list them by package, target and full name. The scanner follows
ordinary Rust module paths. Use the literal ignore attribute directly on a test (`#[test]` or
`#[tokio::test(...)]`, for example); a bare ignore or another reason, including hardware-only tests, does
not opt in. An empty workspace selection fails. CPU and GPU selections can overlap in time:

- CPU crates: verify exact names, binaries and ignored status against `cargo nextest list`, then run with
  `--profile long --run-ignored only` and the same exact filter.
- GPU crates: build `leo-check` (package `leo`, never installed), copy it into the temporary work directory and run
  `gpu-group --selection <gpu.json> --work <dir>` with the CPU crates excluded. This runs cargo's test executables
  directly, one scheduled GPU test process per host at a time (a multi-rank test budgets for both children).
  The script checks both exits and removes the work directory.

**The long check's gate.** Before any GPU test starts, in this order (for focused runs see §8):

1. nested: `LEO_LEASE` set, or under `leoctl acquire` (`LEO_TIMED_LOCK=held` with timed.lock held exclusively);
2. leo.toml: this Mac is `lock_host`, and another host has an ssh alias;
3. `leoctl --json status`: a committed epoch (`epoch.state` is `committed`) with a readable lease queue;
4. the installs actually used, by content, not only their records: here, the `leoctl` on PATH resolves to the `leo`
   this host's sync record names, and that file still has the recorded sha256; on the peer, over batch ssh, its sync
   record's `leo` is this host's (the same synced build), the `leo` that record names is installed there with that
   sha256 (hashed there now), and its state dir (as its shell resolves it) is its record's, so its tests take the GPU
   lock the grant holds. A confirmed difference (another `leoctl` on PATH, an install changed since its sync, a missing
   install) is a fallback with the reason; what cannot be read (an unreadable record or hash) fails closed;
5. the manifest (below) and the audit of each executable;
6. the fixtures: present and intact in host-a's store (by content, below);
7. host-a's available memory: at least 72 GB (48 GB, no less than any declared test peak, + 24 GB floor);
   each test enforces its own declaration again at entry;
8. the plan sends something to host-a, and the revision stages there (every file verified before any rename).

A condition that is known (nested, not the lock host, no other host, **no epoch**, a peer certainly out of step, an
audit finding on leo-check itself, a fixture missing or changed, low memory, nothing to send) prints
`check: GPU tests run on this host only: <reason>` and runs the same verified long selection locally. A
state that is not known (leo.toml unreadable, an epoch state other than none or committed, a lease queue that does not
read, status output that does not parse, ssh failing, a peer record that does not read, a manifest that fails, staging
that fails) fails the stage closed: `check: GPU tests not run: <reason>`, exit 75, nothing dispatched.

**Manifest and coverage.** The manifest is cargo's own: the test executables of `cargo test ... --no-run
--message-format=json`, how cargo runs each (`leo-check capture`, cargo's runner during `cargo test ... --tests --
--list`: argv, cwd and environment) and their tests (`--list --format terse`, and with `--ignored`). Require each
selected name to exist and be ignored, then run only the selected tests (`--ignored --exact`); no doctests.
Every process writes `--logfile`. Reconcile against the selection: each test run once, nothing outside it, and
a non-zero exit explained by a failed or missing test. A remote chunk's checksum-verified
results count as they are: a failure, a non-zero exit, or tests missing after a test process aborted fail the stage,
naming the host and process (`missing: <key> <test> (<unit> on host-a exited 134)`); no rerun replaces them. Any
failure, missing, duplicate, unexpected or mismatched entry fails the stage. The coverage line is always printed, e.g.
`coverage: N tests (I ignored, D doctests) in the manifest, each run once: P passed, F failed`; the reconciled results
are in `<work>/gpu-results.json`.

**Audit.** An executable runs on host-a only if it is a thin arm64 Mach-O, loads dylibs only from `/usr/lib` and
`/System/Library`, has no run path, and holds the workspace path in none of its sections except leo-paths'
compile-time source root, which the staged run overrides with `LEO_SOURCE_ROOT`. Its environment must be reproducible
there too: cargo's package variables and every test override (`LEO_*`, e.g. `LEO_TOKENIZER_JSON`) cross, a path into the
workspace remapped into the staged tree; an override naming a path outside the workspace cannot be reproduced. Per-host
variables (lock markers, the lease, `LEO_CHECK_*`, `LEO_CONFIG`, the memory test hook) never cross, and host-a's own
`LEO_*` other than its lease and memory hook are not given to its tests. A finding keeps that executable on host-b and
is listed (`check: kept on this host by the audit: <key>: <why>`). The routine check audits every executable of its GPU
group too, without the environment part, and fails on a finding: one test that holds the workspace path would keep its
whole executable on host-b. Such a test belongs in a CPU crate; to read a package's own files, use paths relative to the
package directory, or `leo_paths::source_root()`.

**Plan.** On host-b `${XDG_CACHE_HOME:-~/.cache}/leo/check/costs.json` keeps `long_binaries` separate from historical
whole-suite costs used by focused tests. Use a binary's measured costs only for the same selected names; otherwise
estimate 900 s per test. A complete successful local or distributed run updates the measurements, best effort.
Split executables above 300 s by the first two `::` segments, oversized groups by test. Longest first, each
unit goes to the host that would finish first; host-a's projection counts the transfer of executables it
lacks and a per-chunk overhead (*estimates*). Both lanes are balanced for wall time; there is no cap on either lane as a
whole. Each lane targets 300 s chunks (a single test may exceed that), each run under its **own** scoped grant
of its own host and released before the next:

```sh
leoctl acquire --hosts host-a --timed none --timeout 60 --duration D --purpose "check share" -- leo-check share ...
leoctl acquire --hosts host-b --timed none --timeout 60 --duration D --purpose "check share" -- leo-check local-share ...
```

with D = max(600, ceil(2 × the chunk's estimate + 120)) s. After its last test process a chunk gives the cached model
fixtures back on its own host, still under its grant (§1, "At the end of a run"). Long tests that run here without a
grant do not: each test process holds the GPU lock itself and frees it at its exit.

**Locks, in order: timed, GPU.** The long check holds timed.lock shared, not check.lock; each grant
takes `--timed none` because of that, and its host's GPU. Inside a host-b grant, `local-share` verifies it
(`leoctl --json lease verify`: hosts exactly [host-b], timed none) before any test, and the test processes inherit
the lease and nest on the GPU lock through it. Inside a host-a grant, `share` verifies it (hosts exactly [host-a],
timed none), takes one offer from the offer channel, and runs `ssh -T ... <recorded leo> lease-exec --host <rank> --
<stage root>/bin/<leo-check> run-share ...` with the capability on its standard input only (never in an argument, the
environment, a log, an events file or the report; `-T` on every ssh, so no terminal can echo it back). On host-a,
`run-share` verifies the lease there first (hosts exactly [host-a], timed none) and its test processes nest on
host-a's GPU lock through the lease.

**A timed-exclusive run queued first.** A timed-exclusive all-host request queued before a chunk's waits for the
check's shared timed lock while the chunk's ticket waits behind it; `--timeout 60` bounds that wait. Under a
shared hold without a lease, `acquire` allows only `--timed none` with a timeout of at most 60 s. Only its own
admission timeout (exit 75, `not admitted: timed out waiting for ...`, its command never started) counts as not
admitted, and is announced: a host-a chunk then runs on host-b with the rest of host-a's lane; host-b's lane continues
through the ordinary local long path. Tests take `<state>/gpu.lock` themselves, the same GPU lock that a grant
on this host takes, so they never run beside a grant's GPU work. The queued run proceeds once the long check ends.
Any other end before launch (a grant, verification or offer refused, acquire failing otherwise, an
events file that does not read) fails the stage closed.

**Staging.** Under host-a's `<cache>/leo/check`: `bin/<sha256>` (content addressed, leo-check itself included),
`fixtures/<id>/`, and `rev/<key>/` per revision: `inputs` (the tree id, the executables' and fixtures' ids; their
sha256 is the key), `tree.manifest` (its sha256 is the tree id), `tree/` (for the long check, tracked files as they
are on disk; focused runs also stage new files, §8), `xdg/leo/` (links into the fixtures, the tests' data dir),
the run plans and per-chunk records. A tar over the batch ssh carries what host-a lacks;
`leo-check remote prepare` verifies every file's sha256 against the transfer's manifest before any rename. Nothing
warm is trusted by its name: the helper is re-hashed by the peer probe, every executable by the inventory and again
before it is used, and a revision verifies completely (inputs, tree manifest, every file and mode, no extra file, the
data links) or is staged anew. Hashes may be reused from a cache only while a file's inode, size, mtime and ctime are
unchanged (any write changes the ctime, which a process cannot set back); the residual is a change below the file
system (raw device writes) or a reset clock. The long check inventories all revisions and executables. A focused
run asks only about its expected revision key and test executable. `remote prepare` still verifies every input it
reuses; a cache hit saves a transfer, not verification. Before publishing a plan, the peer also checks that the
staged helper still verifies by hash; a missing or changed helper prevents publication.

**Cache lifetime.** On the build host, the long check, focused runs and fixture seeding hold
`<state>/check-stage.lock` shared from the peer probe through publication, never into admission. After publishing,
a focused run drops that hold and tries the lock exclusively, without waiting, to prune before queueing. It skips
pruning if another preparation is in progress. On the peer, publication, cleanup and pruning share one lock.
Automatic pruning skips a busy publication lock or a possibly live transfer. It can remove interrupted deletions
and transfer directories whose process is proven gone. It checks its 40 s budget between removals (60 s SSH
deadline), so a later pass may have work left to do. The `gpu-test: host-a cache:` line on stderr reports why
pruning was skipped or counts revisions removed and kept (including pins), executables removed, unmarked helpers
spared and stale transfers or trees removed. `budget spent` means the pass stopped early.

Any entry in a revision's `runs/` pins it, even before launch, between chunks or with only a stop fence left.
Cleanup removes a run only once it can no longer start or be running. A lost acknowledgement after sending
triggers one best-effort cleanup of that run, not another transfer. Automatic pruning keeps every pinned revision
plus the two most recently used idle revisions, their executables, the current helper and each pinned run's helper.
Only unused executables identified as retired test inputs or marked as verified helpers can be removed. A run
without a helper record protects possible older helpers. Unreadable pins prevent unsafe removal; a pruning
failure is reported but does not fail the test. Fixtures and unmarked helpers are never pruned automatically.

An older preparer without `check-stage.lock` can lose a cached test executable between inventory and transfer.
Preparation then fails before queueing; an unpinned focused run stays on the build host. Killing a focused runner
with SIGKILL while queued leaves its staged revision and executables pinned until manual idle maintenance.

For idle maintenance, including unsettled leftovers, run `leo-check remote gc` with the staged helper on host-a
**only when neither host has work preparing, queued or running**. It keeps the two newest idle revisions but does
not protect queued runs.

**Fixtures.** Never copied during a check. `leo-check seed-fixtures --host host-a` copies the tests' data there
explicitly: every `tests/refs.lock` bundle (checked against its `MANIFEST.sha256`) and every
`leo_paths::TEST_FIXTURES` dir (the reduced model, the model metadata, the test draft), each
verified on host-a before its rename. Both sides identify a fixture by content: here, a bundle's manifest must hash to
its id and every payload it lists must match it (a missing or changed payload is a fallback, so the tests that need it
run, and fail, here exactly as in the single-host check, never pass on host-a's warm copy); a directory is identified
by the sha256 of its files' list. For `models/flash-1017` that list and the seed payload contain only
`config.json`, `provenance.json`, and `tokenizer.json`; the snapshot's linked Engram weights are not test metadata.
The peer check verifies host-a's copy against its list (no empty list, exactly the
listed files, each file's content, the cache rule above). The first seed is about 30 GB (*estimate*); host-a's free
disk must allow it. A fixture missing or changed in host-a's store is a fallback, named, with the seed command.
A `regression-baseline <sha256> tests/regression/<file>` pin in `tests/refs.lock` is checked against the in-repo
file, not seeded as a data fixture. Track the file in git so it travels with the staged tree.

**Lost shares.** A host-a chunk that launched and brought back no verified `done` is rerun only with two proofs. First,
positive evidence that the session was cut off rather than ended: ssh's own exit 255 (the connection failed or
dropped), the ssh client ended by a signal, the share's own deadline (`--duration` less a margin) or a signal to the
share (acquire's `--duration`, an interrupt); the share records it as `lost`. Second, every process record the chunk
delivered before that exited 0 and is valid for its unit: the chunk's units in order, each once; its records readable;
each of its unit's tests exactly once, nothing else, ignored exactly as the manifest says, none failed. Any delivered
non-zero exit is evidence, 143 and 137 included: a SIGTERM or SIGKILL at the session's end cannot be told from an
independent one. What a rerun replaces is only the work whose record never came back (a process cut off by a lost link
delivers nothing more; once the share stops reading at its deadline or signal, nothing later is recorded). Then
`remote stop` puts up a fence in the chunk's run dir (no runner starts a test once it stands; a runner
records itself, then checks it, so a late or delayed start exits at once), stops the recorded processes (pid and start
time; lease-exec observed; the runner's process group) and reads the record again until it is stable. Only when that
stop is confirmed are its tests rerun on host-b, once, announced as `check: host-a share lost (<why>); its stop there
is confirmed; rerunning its N tests here`; the chunk's partial results (all valid and passing) are discarded whole.

Everything else fails the stage, after the same stop is attempted, and keeps what was delivered as results (a known
failure is never erased by a later disconnect): a refusal there (the lease does not verify on host-a, or its claim
fails: exit 75); any other end of the session (lease-exec's 127 when its helper does not start, the remote command's
1, a clean 0 with no `done`, any other code, ssh still running after its output ended); no recorded end at all; a
completion that fails its checksum or a line that does not read; a delivered process that failed, exited non-zero
(143 and 137 too, even when a later one completed), or does not match its unit (`failed on host-a: ...`, `run more
than once`, `not in the manifest`); an unconfirmed stop;
an events file that does not read. The coverage attributes the unrun tests to it. A host-b chunk that ends without its
results always fails the stage, keeping what it delivered. Only a proven non-admission (acquire's own admission
timeout, its command never started) sends the not-yet-run tests to host-b without a launch. SIGINT, SIGTERM or SIGHUP
stops the acquires (which end the remote session, and lease-exec the remote group) and the local tests, then exits
128+n.

**Report.** `gpu-group` prints per-host GPU-test seconds, processes, admitted chunks (not planned chunks),
admission waits, staging seconds and bytes, GPU-lock waits; the quiet-hours throttle (labelled);
fallback, lost-share and audit lines; and coverage.

**Tests.** `crates/leo-check` unit tests cover the manifest, selection, logfile records, reconciliation, Mach-O
audit, plan, environment overrides, staging and remote side. The long tier adds
`crates/leo/tests/check_dispatch.rs` end to end through the real CLI with the fake host-a of the lease tests (local fallback with no epoch;
both hosts' grants verified inside the tests, `-T` on every ssh, no capability in any file; coverage equal to a
single-host run; remote failure; remote abort failing; a lease refused on host-a; a session ending
with 127, 1 or 0 and no result; a failed process, or a finished one with doctored results, then a disconnect; a
disconnect rerun exactly once; duration; a delayed launch; interrupt; unreadable events; doctored results; admission
timeout; a queued timed-exclusive run; peer mismatch; installed executables changed or another leoctl on PATH; audit;
test overrides; fixtures, and a local payload changed after a warm run; memory; nesting; uncertain states; two chunks;
an unconfirmed stop; a second run restaging);
`tools/test_check_lock.py` checks the routine command with and without the compatibility variable.

**Residual risks.** A test process that detaches from its process group and the record escapes the stop; it keeps its
part of the lease, so host-a is not admitted again until it exits (fails closed, but the stop is reported confirmed).
Per-test memory peaks are not recorded in the plan. Costs are per scheduled
unit, not necessarily per test. Shared state across groups may show up only in a distributed run.

## 5. Host-scoped leases

Scoped grants, the offer channel and `lease-exec` work under a committed lease epoch
(see [docs/leases.md](leases.md), section 13). Begin requires the freeze and `--frozen`. With no epoch, the GPU
stage uses the same selection locally; unknown state fails closed (docs/ops.md §3).

Routine CLI coverage includes the no-epoch audit in `lease_audit.rs`,
`a_fresh_install_can_sync_and_plan`, `a_fresh_install_bootstraps_an_epoch` and
`rank_applet_needs_an_epoch_but_help_works`. Routine leased run tests cover env and run-dir recording, the RDMA device
override, the wired collector warning and peer failure. The long tier adds `a_fresh_install_holds_and_serves_long`.

## 6. Reading the long check

Before distribution, seed fixtures once (§4), and check the epoch and synced installs. The dispatch report tells
whether both hosts actually ran tests. Compare the scanner list with the CPU count and GPU coverage, not with
the whole workspace's ignored count. Record wall, waits, transfer and throttle state; a fallback is not a two-host
measurement. Check for outstanding grants with `leoctl --json status`. Investigate a coverage mismatch or an
unconfirmed stop before another run (docs/lease-recovery.md).

## 7. Process-per-test measurements (2026-12-22)

Before changes: host-b, unthrottled, no resident segment, nextest 0.9.152, non-ignored tests. CPU: one run
at 30 threads, 1,103 tests, 1,436.8 s sum / 70.4 s wall. GPU: one process at a time in 16 single-host scoped
grants, 1,008 tests, 1,646.1 s sum / 1,646.2 s nextest wall excluding cargo and listing. Of 2,111 tests,
168 exceeded 5 s (79 CPU, 89 GPU). This profiles individual costs, not the wall of a combined check.

### Per-test changes

Seconds, 2026-12-22, nextest on host-b. Before: the profile above. After: focused development runs, **not**
predictions for a loaded host or the final check. GPU timings are unthrottled, one process at a time, with the
mapped fixtures and bulk copy where applicable. Unless marked otherwise, CPU after times are maxima from three
parallel CPU runs, including the slowest part of a split. A dash means no separate measurement or no such
case. Times separated by + are individual cases in order, not a combined test.

One row per original test (including splits); `same` means the original name, `_long` or `_all` appends that
suffix, and `*` groups split cases. Long names run in §4, not in the routine suite. `cf.` identifies related
routine coverage, **not** an equivalent end-to-end test. In particular a service restart, a complete distributed
run or a statistical power check need not have a short equivalent. The scanner in §4 lists exact long names.

#### CPU crates

† One 12-thread nextest CPU run on 2026-12-22: 1,132 passed, 28.704 s span, 268.975 s sum, maximum 2.287 s
(host load average 18.14 → 17.64). The fence test covers all 25 public-state pairs in five shards. The socket
test holds the sender through the actual timeout; the stop-fence test uses a shorter settlement interval.
The fake remote candidate disconnects only on the broker's second try. See the next table for split cases
that moved to check-long.

| Original | Before s | Routine name or related coverage | After s | Long name, s if measured |
|---|---:|---|---:|---|
| `leo-check` `remote::tests::stop_kills_recorded_processes_and_reports_what_is_left` | 13.309 | same | 1.317 | — |
| `leo-check` `remote::tests::the_stop_fences_late_and_delayed_starts` | 2.123 | same | 0.507 † | — |
| `leo-engine::loopback` `throttled_requests_decode_alike_and_both_ranks_rest_alike` | 9.168 | `throttled_requests_plain_*`, `throttled_requests_spec_*` | 1.548 | — |
| `leo-engine::loopback` `cancels_mid_decode_land_at_a_tick_and_leave_the_others_alone` | 6.078 | `cancels_mid_decode_*` | 1.249 | — |
| `leo-engine::loopback` `late_idle_memory_report_does_not_replace_the_next_sample` | 4.028 | `leo-engine::engine::memory_reply_ignores_the_previous_samples_report` | 0.01 | `_long` |
| `leo-engine` `control::tests::vision_report_ready_demux` | 4.037 | same | 1.052 | — |
| `leo-lock::admission_process` `a_death_at_any_segment_step_leaves_nothing_behind` | 8.981 | `death_during_segment_attach_*`, `death_during_segment_fill_*` | 0.627 | — |
| `leo-lock::admission_process` `admitting_against_a_concurrent_end` | 7.616 | `admitting_against_a_concurrent_end*` | 0.875 | — |
| `leo-lock::admission_process` `a_holder_killed_at_each_step_leaves_a_replacement_waiting_for_its_users` | 5.971 | `holder_death_*` | 0.664 | — |
| `leo-lock::admission_process` `a_one_of_death_at_any_step_leaves_nothing_behind` | 3.407 | `a_one_of_grant_takes_the_free_host` | — | `_long` |
| `leo-lock::admission_process` `a_death_at_any_step_leaves_nothing_behind` | 2.948 | `death_during_admit_*` | 0.423 | — |
| `leo-lock::epoch_process` `a_death_at_any_begin_step_is_recovered` | 6.981 | `death_at_begin_steps_*` | 0.894 | — |
| `leo-lock::epoch_process` `a_death_at_any_managed_begin_step_is_recovered` | 7.123 | `death_at_managed_begin_steps_*` | 0.911 | — |
| `leo-lock::epoch_process` `a_death_at_any_end_step_is_recovered` | 7.394 | `death_at_end_steps_is_recovered_*` | — | `death_at_end_steps_is_recovered_*_long` |
| `leo-lock::lock` `release_never_wedges_the_run_lock_under_concurrent_requests` | 6.278 | `release_never_wedges_the_run_lock_*` | 0.205 | —  The lock and its test are removed (historical timings). |
| `leo-lock::remote_process` `recovery_ends_race_late_brokers_and_each_other` | 4.844 | `recovery_ends_race_late_brokers_and_each_other*` | — | `recovery_ends_race_late_brokers_and_each_other_*_long` |
| `leo-lock::remote_process` `the_end_waits_for_pending_handoffs` | 3.75 | same | — | `the_end_waits_for_descriptors_in_flight_long` |
| `leo-lock` `scope_tests::every_ordered_pair_of_three_host_scopes_agrees_with_the_kernel` | 15.145 | `scope_tests::three_hosts_*` | 0.26 | — |
| `leo-lock` `scope_tests::every_ordered_pair_of_two_host_scopes_agrees_with_the_kernel` | 12.386 | `scope_tests::two_hosts_*` | 0.136 | — |
| `leo-lock` `segment_tests::segment_never_attached_and_drained_host_1` | 14.811 | `segment_tests::segment_never_attached_and_drained_host_1*` | 2.607 | — |
| `leo-lock` `segment_tests::segment_never_attached_and_drained_host_0` | 14.427 | `segment_tests::segment_never_attached_and_drained_host_0*` | 0.546 | — |
| `leo-lock` `epoch_tests::a_crash_at_any_begin_step_is_recovered` | 9.337 | `epoch_tests::crash_at_begin_steps_*` | 1.16 | — |
| `leo-lock` `epoch_tests::a_crash_at_any_end_step_is_recovered` | 12.897 | `epoch_tests::crash_at_end_steps_*` | 0.536 | — |
| `leo-lock` `epoch_tests::a_crash_at_any_managed_begin_step_is_recovered` | 4.935 | `epoch_tests::crash_at_managed_begin_steps_*` | 0.695 | — |
| `leo-lock` `epoch_tests::a_reboot_at_any_begin_or_end_step_is_rebound_and_finished` | 12.822 | `epoch_tests::reboot_at_begin_steps_*`, `epoch_tests::reboot_at_end_steps_*` | 1.082 | — |
| `leo-lock` `epoch_tests::a_managed_epoch_ends_only_through_the_fenced_end` | 6.686 | `epoch_tests::a_managed_epoch_ends_only_through_the_fenced_end`, `epoch_tests::managed_epoch_ending_requires_fenced_end_*` | 1.105 | — |
| `leo-lock` `epoch_tests::a_successor_during_retirement_is_left_alone` | 5.521 | `epoch_tests::successor_during_retirement_is_left_alone_*` | 0.926 | — |
| `leo-lock` `epoch_tests::a_crash_inside_any_journal_write_lands_on_one_side` | 5.145 | `epoch_tests::crash_inside_intent_journal_write`, `epoch_tests::crash_inside_planned_journal_write`, `epoch_tests::crash_inside_committed_journal_write`, `epoch_tests::crash_inside_ending_journal_write` | 1.325 | — |
| `leo-lock` `epoch_tests::a_stalled_reaper_at_publication_displaces_or_fails` | 3.96 | `epoch_tests::stalled_reaper_at_publication_*` | 0.493 | — |
| `leo-lock` `epoch_tests::a_damaged_committed_epoch_fails_closed` | 3.153 | `epoch_tests::damaged_committed_epoch_fails_closed_*` | 0.329 | — |
| `leo-lock` `epoch_tests::a_rebind_without_the_evidence_is_refused_and_changes_nothing` | 3.184 | `epoch_tests::rebind_refuses_*` | 0.454 | — |
| `leo-lock` `segment_tests::segment_handshake_answers_only_the_live_generation` | 4.409 | `segment_tests::segment_handshake_answers_only_the_live_generation`, `segment_tests::segment_handshake_times_out_for_a_silent_peer`, `segment_tests::segment_release_times_out_for_a_silent_peer` | 2.023 | — |
| `leo-lock` `fence_tests::a_guard_and_a_coarse_acquire_race_to_exactly_one_winner` | 3.866 | `fence_tests::guard_races_coarse_acquire_*` | 0.583 | — |
| `leo-lock` `fence_tests::inspection_and_retirement_of_every_state_combination` | 1.757 | `fence_tests::inspection_and_retirement_*` | 0.234 † | — |
| `leo-shm::scoped` `fill_publish_attach_release_bye_reclaim` | 0.583 | same | 0.358 | — |
| `leo-shm` `client::tests::transient_failures_are_not_refused` | 0.176 | same | 0.013 | — |
| `leo-shm` `net::tests::a_stalled_sender_times_out` | 3.358 | same | 0.665 † | — |
| `leo::launch` `sync_installs_from_path_and_records_every_host` | 4.665 | same | 0.491 | — |
| `leo::lease_any` `a_failing_candidate_is_dropped_and_a_waiter_leaves_nothing_behind` | 4.647 | — | — | `a_failing_candidate_is_dropped_long`, `an_any_host_waiter_leaves_nothing_on_*_long` |
| `leo::lease_audit` `every_gated_leoctl_command_refuses_where_it_has_no_authority` | 8.875 | — | — | `gated_leoctl_commands_*_long` |
| `leo::lease_epoch` `begin_preflight_refuses_without_changing_state` | 3.929 | `begin_preflight_refuses_*` | — | `begin_preflight_refuses_old_lock_and_admission_paths_long` |
| `leo::lease_epoch` `plan_begin_status_end_and_begin_again` | 3.429 | `epoch_plan_and_begin_preconditions_change_nothing` | — | `epoch_begin_status_end_and_begin_again_long` |
| `leo::lease_hold` `a_hold_killed_at_any_stage_leaves_nothing_live` | 9.747 | — | — | `hold_killed_*_long` |
| `leo::lease_hold` `no_flag_capability_or_copied_lease_makes_a_holder_or_an_attach` | 3.57 | `hold_with_zero_timeout_names_the_blocking_lease` | — | `_long` |
| `leo::quiet` `on_lasts_until_the_next_boundary_and_auto_removes_it` | 5.797 | `on_lasts_until_the_next_boundary`, `auto_removes_the_remote_override` | — | `status*_the_remote_override_and_thermals_long` |

#### CPU integration cases in check-long

The table gives the **exact long names**; remove `_long` for the earlier name where applicable. For 27 of these 105
cases the routine suite exercises the specific behaviour stated, not necessarily the full sequence. For the other 78
the distinctive flow runs only in check-long. A neighbouring helper test is not a substitute. Long cases added after
these measurements are not listed (such as those of `leo::lease_serve_restart`, `leo::lease_acquire` and the
`_under_a_lease_long` ones of `leo::launch`).
The two timing columns are the original profile and, where available, a later loaded combined nextest run on
2026-12-22 before the move (or a separate loaded CPU run marked `rescan`). A kill time is not a completed run.
The times refer to the inputs at measurement, not to the duration of the long cases. The long suite uses the full
100,000 report samples for the stalled socket, 5 s for hold expiry and 8 s for direct holder expiry. The short
scoped expiry case moved to the long suite with a 5 s TTL.

| Long case | Original s | Before move s | Routine coverage |
|---|---:|---:|---|
| `leo-check` `dispatch::tests::doctests_of_every_rustdoc_harness_are_collected_long` | 1.477 | 4.621 | No routine coverage; long tier only. Routine parsing and reconciliation do not exercise the separate rustdoc harnesses or real Cargo collection. |
| `leo-check` `remote::tests::warm_inputs_are_verified_again_on_every_run_long` | 0.425 | 2.568 | No routine coverage; long tier only. The routine same-stat executable corruption test covers that constituent case, not the multi-damage revision rejection and restaging matrix. |
| `leo-engine::loopback` `a_negative_priority_head_keeps_waiting_when_the_budget_drops_long` | 3.132 | 3.142 | No routine coverage; long tier only. |
| `leo-engine::loopback` `idle_memory_refresh_is_bilateral_and_rechecks_the_queued_head_long` | 3.12 | 3.126 | No routine coverage; long tier only. |
| `leo-engine::loopback` `idle_memory_report_timeout_keeps_serving_with_previous_budget_long` | 3.026 | 3.021 | No routine coverage; long tier only. |
| `leo-engine::loopback` `late_idle_memory_report_does_not_replace_the_next_sample_long` | 4.028 | — | leo-engine `engine::memory_reply_ignores_the_previous_samples_report` exercises the outdated report ID being skipped in the real receive loop; waiting for the next bilateral refresh is long only. |
| `leo-engine::loopback` `random_batched_speculative_workloads_equal_their_reference_on_both_ranks_long` | 2.439 | 2.667 | No routine coverage; long tier only. |
| `leo-engine::loopback` `random_batched_workloads_equal_the_reference_on_both_ranks_long` | 2.688 | 2.974 | No routine coverage; long tier only. |
| `leo-engine::loopback` `rank1_keeps_processing_controls_when_report_writes_stall_long` | 5.308 | 3.031 | No routine coverage; long tier only. The actual concurrent controls during a saturated live report socket are not tested by the routine readiness demux. |
| `leo-engine::loopback` `vision::vision_bad_peer_never_runs_tick_long` | 10.02 | — | No routine coverage; long tier only. The live peer that keeps the report channel open through the production deadline is only tested here. The routine disconnected-peer case exercises only the EOF variant. |
| `leo-lock::admission_process` `a_detached_holder_of_one_grant_descriptor_blocks_the_end_long` | 2.636 | 1.691 | No routine coverage; long tier only. |
| `leo-lock::admission_process` `a_one_of_death_at_any_step_leaves_nothing_behind_long` | 3.407 | 1.680 (rescan) | No routine coverage; long tier only. |
| `leo-lock::admission_process` `an_attach_racing_a_replace_ends_whole_long` | 2.719 | 1.644 | No routine coverage; long tier only. |
| `leo-lock::epoch_process` `a_death_inside_the_rebind_lands_on_one_side_long` | 2.067 | 1.726 (rescan) | leo-lock `epoch_tests::a_crash_inside_the_rebind_lands_on_one_side` interrupts the same rebind journal writes at each step and tests both atomic outcomes in-process; process kill is long only. |
| `leo-lock::epoch_process` `death_at_end_steps_is_recovered_1_long` | — | 1.893 (rescan) | leo-lock `epoch_tests::crash_at_end_steps_*` and `epoch_tests::crash_inside_ending_journal_write_lands_on_one_side` exercise recovery at the end/retire and journal-write points in-process; process kill is long only. |
| `leo-lock::epoch_process` `death_at_end_steps_is_recovered_2_long` | — | 1.835 (rescan) | leo-lock `epoch_tests::crash_at_end_steps_*` and `epoch_tests::crash_inside_ending_journal_write_lands_on_one_side` exercise recovery at the end/retire and journal-write points in-process; process kill is long only. |
| `leo-lock::epoch_process` `death_at_end_steps_is_recovered_3_long` | — | 1.707 (rescan) | leo-lock `epoch_tests::crash_at_end_steps_*` and `epoch_tests::crash_inside_ending_journal_write_lands_on_one_side` exercise recovery at the end/retire and journal-write points in-process; process kill is long only. |
| `leo-lock::epoch_process` `death_at_end_steps_is_recovered_5_long` | — | 1.612 (rescan) | leo-lock `epoch_tests::crash_at_end_steps_*` and `epoch_tests::crash_inside_ending_journal_write_lands_on_one_side` exercise recovery at the end/retire and journal-write points in-process; process kill is long only. |
| `leo-lock::remote_process` `recovery_ends_race_late_brokers_and_each_other_2_long` | — | 1.831 (rescan) | No routine coverage; long tier only. |
| `leo-lock::remote_process` `recovery_ends_race_late_brokers_and_each_other_4_long` | — | 1.684 (rescan) | No routine coverage; long tier only. |
| `leo-lock::remote_process` `the_end_waits_for_descriptors_in_flight_long` | — | 2.618 | No routine coverage; long tier only. |
| `leo-shm::scoped` `an_expired_holder_waits_for_its_users_long` | — | 1.934 (short TTL) | No routine coverage; long tier only. Routine scoped tests cover explicit-release draining, not expiry while a grant keeps the users lock held. |
| `leo::focus_dispatch` `a_failure_on_host_a_exits_101_and_is_not_rerun` | 5.721 | — | No routine coverage; long tier only. |
| `leo::focus_dispatch` `a_transport_loss_on_host_a_is_stopped_there_and_not_rerun` | 7.535 | — | No routine coverage; long tier only. |
| `leo::focus_dispatch` `an_interrupt_during_the_run_on_host_a_stops_it_there` | 7.366 | — | No routine coverage; long tier only. |
| `leo::focus_dispatch` `an_interrupt_while_queued_exits_130_and_leaves_no_ticket_long` | 3.3 | 4.515 | No routine coverage; long tier only. |
| `leo::focus_dispatch` `an_untracked_file_keeps_the_run_on_host_b_long` | 2.37 | 5.006 (kill) | No routine coverage; long tier only. |
| `leo::focus_dispatch` `nested_it_runs_only_under_a_grant_that_holds_this_host_long` | 1.308 | 3.272 | leo-check `focus::tests::the_gate` exercises allowed and refused nesting based on the verified grant and current host; child execution is long only. |
| `leo::focus_dispatch` `not_admitted_in_time_it_exits_75_with_nothing_run_or_queued_long` | 3.321 | 4.462 | No routine coverage; long tier only. |
| `leo::focus_dispatch` `pinned_to_host_b_it_runs_here_under_a_grant_of_host_b_long` | 1.091 | 3.742 | No routine coverage; long tier only. |
| `leo::focus_dispatch` `with_host_b_busy_the_run_is_placed_on_host_a_and_verified_there_long` | 2.774 | 5.005 (kill) | No routine coverage; long tier only. |
| `leo::focus_dispatch` `without_an_epoch_cargo_runs_unchanged_after_one_line_long` | 1.007 | 2.864 | leo-check `focus::tests::the_gate` exercises the no-epoch route to local Cargo; the actual stdout and Cargo invocation are long only. |
| `leo::holder` `attach_bitwise_and_ttl_bye_long` | 8.143 | 1.643 | No routine coverage; long tier only. |
| `leo::launch` `config_flag_reaches_sync_the_launcher_and_the_ranks_long` | 2.956 | 2.856 | No routine coverage; long tier only.  Current name: `config_flag_reaches_sync_the_launcher_and_the_ranks_under_a_lease_long`. |
| `leo::launch` `observability_ports_are_forwarded_over_rank_0s_ssh_long` | 2.479 | 2.574 | No routine coverage; long tier only.  Current name: `observability_ports_are_forwarded_over_rank_0s_ssh_under_a_lease_long`. |
| `leo::launch` `sync_repair_and_launch_through_both_install_records_long` | — | — | No routine coverage; long tier only.  The launch takes a verified lease. |
| `leo::lease` `a_default_lease_runs_ranks_that_verify_on_both_hosts_long` | 1.412 | 1.614 | No routine coverage; long tier only. |
| `leo::lease` `a_detached_remote_descendant_keeps_the_epoch_from_ending_long` | 2.892 | 3.015 | No routine coverage; long tier only. |
| `leo::lease` `an_owner_stays_while_its_held_record_does_not_read_long` | 1.191 | 1.566 (rescan) | No routine coverage; long tier only. |
| `leo::lease` `bypass_attempts_are_refused_long` | 1.385 | 1.518 | No routine coverage; long tier only. |
| `leo::lease` `disconnects_never_release_by_assumption_long` | 2.159 | 2.073 | No routine coverage; long tier only. |
| `leo::lease` `hosts_are_selected_by_name_and_disjoint_leases_run_together_long` | 2.912 | 2.811 | leoctl `lease::tests::host_names_select_hosts_and_unknown_names_are_usage_errors` exercises selection by configured name; leo-lock `admission_tests::disjoint_hosts_run_together_and_a_conflict_times_out_cleanly` admits disjoint scopes concurrently. Cross-host process execution remains long. |
| `leo::lease` `stale_authority_is_refused_long` | 2.19 | 1.878 | leo-lock `authority_tests::verify_accepts_a_live_grant_and_refuses_forged_or_stale_ones` and `authority_tests::a_record_of_another_epoch_is_stale` exercise actual stale authority verification; the same checks through applets are long only. |
| `leo::lease` `status_keeps_a_surviving_lease_and_says_what_it_cannot_read_long` | 2.714 | 3.627 | No routine coverage; long tier only. |
| `leo::lease` `status_shows_a_running_lease_with_its_owner_and_timing_long` | 2.368 | 2.839 | No routine coverage; long tier only. |
| `leo::lease` `transitions_and_uncertain_states_refuse_everything_long` | 3.438 | 5.003 (kill) | leoctl `tests::the_gate_decides_every_command` exercises fail-closed routing in a refused epoch; leo-lock `admission_tests::an_epoch_that_is_not_committed_admits_nothing` exercises the admission refusal. The full CLI/state matrix is long only. |
| `leo::lease_any` `a_failing_candidate_is_dropped_long` | — | 2.039 | leo-lock `broker_tests::a_failing_remote_candidate_is_dropped` exercises dropping a failed remote candidate and granting the local fallback (or refusing when no candidate remains). CLI exit/output and remote process cleanup remain long. |
| `leo::lease_any` `an_any_host_request_keeps_its_place_among_scoped_requests_long` | 4.147 | — | leo-lock `admission_tests::one_of_waits_for_an_older_conflicting_request_on_each_candidate` and `admission_tests::younger_requests_queue_behind_a_one_of_request` exercise the ordering on both sides of a one-of request. The five-process combination is long only. |
| `leo::lease_any` `an_any_host_waiter_leaves_nothing_on_signal_long` | — | 3.729 | No routine coverage; long tier only. |
| `leo::lease_any` `an_any_host_waiter_leaves_nothing_on_timeout_long` | — | 3.415 | No routine coverage; long tier only. |
| `leo::lease_any` `any_host_takes_the_first_free_host_and_host_a_when_host_b_is_busy_long` | 2.694 | 3.843 | leo-lock `admission_tests::one_of_takes_the_first_free_candidate_in_order` and `broker_tests::one_of_takes_the_remote_candidate_when_the_local_one_is_busy` exercise the exact candidate policy and remote fallback. Remote command verification is long only. |
| `leo::lease_audit` `gated_leoctl_commands_boot_changed_long` | — | 3.192 | leoctl `tests::the_gate_decides_every_command` exercises the route matrix for the refused gate decision. Deriving that decision through the CLI with this on-disk state, including the no-write assertions, is long only. |
| `leo::lease_audit` `gated_leoctl_commands_committed_long` | — | 2.698 | leoctl `tests::the_gate_decides_every_command` exercises the route matrix for the committed gate decision. Deriving that decision through the CLI with this on-disk state, including the no-write assertions, is long only. |
| `leo::lease_audit` `gated_leoctl_commands_corrupt_long` | — | 3.175 | leoctl `tests::the_gate_decides_every_command` exercises the route matrix for the refused gate decision. Deriving that decision through the CLI with this on-disk state, including the no-write assertions, is long only. |
| `leo::lease_audit` `gated_leoctl_commands_lease_host_long` | — | 2.818 | leoctl `tests::the_gate_decides_every_command` exercises the route matrix for the refused gate decision. Deriving that decision through the CLI with this on-disk state, including the no-write assertions, is long only. |
| `leo::lease_audit` `gated_leoctl_commands_none_long` | — | 2.146 (earlier long test) | Now covered by the routine CLI audit of bootstrap commands, refusals with exit 75 and no writes. |
| `leo::lease_audit` `gated_leoctl_commands_orphan_long` | — | 2.704 | leoctl `tests::the_gate_decides_every_command` exercises the route matrix for the refused gate decision. Deriving that decision through the CLI with this on-disk state, including the no-write assertions, is long only. |
| `leo::lease_audit` `gated_leoctl_commands_pending_long` | — | 3.819 | leoctl `tests::the_gate_decides_every_command` exercises the route matrix for the refused gate decision. Deriving that decision through the CLI with this on-disk state, including the no-write assertions, is long only. |
| `leo::lease_audit` `gated_leoctl_commands_unreadable_long` | — | 2.581 | leoctl `tests::the_gate_decides_every_command` exercises the route matrix for the refused gate decision. Deriving that decision through the CLI with this on-disk state, including the no-write assertions, is long only. |
| `leo::lease_audit` `the_applets_run_directly_hold_nothing_and_run_nothing_long` | 1.182 | 1.760 | No routine coverage; long tier only. |
| `leo::lease_audit` `the_rank_refuses_without_a_verified_lease_long` | 2.756 | 3.605 | No routine coverage; long tier only. |
| `leo::lease_epoch` `a_detached_descendant_blocks_the_fenced_end_long` | 2.782 | 3.494 | No routine coverage; long tier only. |
| `leo::lease_epoch` `a_failed_witness_probe_does_not_say_absent_long` | 2.056 | 2.190 | No routine coverage; long tier only. |
| `leo::lease_epoch` `a_false_lock_host_reboot_claim_is_refused_long` | 2.093 | 2.798 | leo-lock `epoch_tests::rebind_refuses_without_a_verified_journal` exercises the same-boot/invalid-evidence refusal and no state changes; propagation through the CLI across hosts is long only. |
| `leo::lease_epoch` `a_lock_host_reboot_is_rebound_then_ended_long` | 1.337 | 1.515 (rescan) | leo-lock `broker_tests::a_rebooted_lock_host_rebinds_and_ends_with_its_fences` exercises the actual rebind followed by the fenced end; the installed commands and witness processes are long only. |
| `leo::lease_epoch` `an_ssh_outage_fails_closed_until_it_ends_long` | 6.565 | — | No routine coverage; long tier only. |
| `leo::lease_epoch` `begin_preflight_refuses_old_lock_and_admission_paths_long` | — | 1.537 | No routine coverage; long tier only. |
| `leo::lease_epoch` `epoch_begin_status_end_and_begin_again_long` | — | 2.490 | No routine coverage; long tier only. |
| `leo::lease_epoch` `leftovers_of_an_interrupted_end_are_removed_long` | 1.885 | 1.810 | No routine coverage; long tier only. |
| `leo::lease_epoch` `recover_intent_and_planned_and_fence_the_leftover_witness_long` | 2.669 | 2.746 | No routine coverage; long tier only. |
| `leo::lease_epoch` `unverified_remote_reboot_claims_are_refused_long` | 1.66 | 1.777 | leo-lock `broker_tests::a_rebooted_remote_host_is_ended_only_with_its_verified_measurement` exercises refusal for missing/wrong reboot evidence and accepts a verified claim. The witness/app installed CLI flow is long only. |
| `leo::lease_hold` `a_fill_is_attached_released_and_the_epoch_ends_clean_long` | 4.106 | 2.841 | No routine coverage; long tier only. |
| `leo::lease_hold` `a_killed_remote_claimant_leaves_only_a_stale_advertisement_long` | — | 1.501 | No routine coverage; long tier only. |
| `leo::lease_hold` `a_replace_waits_for_the_attach_and_the_old_generation_is_gone_long` | 6.647 | — | No routine coverage; long tier only. |
| `leo::lease_hold` `a_ttl_drain_waits_for_its_users_without_a_deadline_long` | 43.884 | — | No routine coverage; long tier only. Expiry through both hosts and a grant still held after the stop grace are long only; explicit release is not a TTL test. |
| `leo::lease_hold` `hold_killed_after_admission_long` | — | 2.376 | No routine coverage; long tier only. |
| `leo::lease_hold` `hold_killed_during_claim_long` | — | 2.511 | No routine coverage; long tier only. |
| `leo::lease_hold` `hold_killed_during_drain_long` | — | — | No routine coverage; long tier only. |
| `leo::lease_hold` `hold_killed_during_fill_long` | — | 2.651 | No routine coverage; long tier only. |
| `leo::lease_hold` `interrupted_holds_leave_nothing_live_and_the_next_fill_reclaims_long` | 4.246 | 3.984 | No routine coverage; long tier only. |
| `leo::lease_hold` `no_flag_capability_or_copied_lease_makes_a_holder_or_an_attach_long` | 3.57 | 4.385 | No routine coverage; long tier only. |
| `leo::lease_hold` `repeated_attaches_leave_the_epoch_clean_long` | — | — | No routine coverage; long tier only. |
| `leo::lease_serve` `a_hold_that_expires_under_the_service_is_replaced_long` | 9.216 | — | No routine coverage; long tier only. |
| `leo::lease_serve` `a_killed_supervisor_leaves_no_rank_and_no_lease_long` | 6.751 | — | No routine coverage; long tier only. |
| `leo::lease_serve` `a_non_preemptible_service_is_named_by_the_waiting_acquire_and_keeps_serving_long` | 7.455 | — | No routine coverage; long tier only. |
| `leo::lease_serve` `a_queued_acquire_makes_the_service_yield_and_it_comes_back_on_the_same_endpoint_long` | 7.979 | — | No routine coverage; long tier only. |
| `leo::lease_serve` `a_segment_released_under_the_service_is_replaced_by_a_new_hold_long` | 8.258 | — | No routine coverage; long tier only. |
| `leo::lease_serve` `service_starts_and_stops_under_its_own_lease_long` | — | 5.004 (kill) | No routine coverage; long tier only. |
| `leo::lease_serve` `stop_while_the_service_drains_for_a_queued_lease_long` | 5.086 | — | No routine coverage; long tier only. |
| `leo::lease_serve` `stop_while_the_service_waits_for_its_lease_long` | 2.531 | 4.077 | No routine coverage; long tier only. |
| `leo::lease_serve` `the_cooperative_serve_holds_a_grant_of_its_own_and_stops_on_request_long` | 4.179 | — | No routine coverage; long tier only. |
| `leo::lease_serve` `the_exclusive_serve_needs_an_attach_lease_and_refuses_cooperative_flags_long` | 2.583 | 4.071 | No routine coverage; long tier only. |
| `leo::lease_serve` `the_exclusive_serve_runs_under_an_attach_lease_and_stops_with_it_long` | 3.404 | 5.003 (kill) | No routine coverage; long tier only. |
| `leo::lease_sync` `a_grant_anchor_lost_during_copy_makes_sync_outcome_uncertain_long` | 3.186 | 5.003 (kill) | No routine coverage; long tier only. |
| `leo::lease_sync` `interrupted_copy_is_recoverable_without_accepting_an_unrelated_anchor_long` | 4.863 | — | No routine coverage; long tier only. |
| `leo::lease_sync` `scoped_sync_needs_a_verified_all_host_timed_exclusive_lease_long` | 3.945 | 3.596 | leoctl `sync::tests::scoped_sync_requires_every_host_and_exclusive_timing` executes the exact scope check; leo-lock `authority_tests::verify_accepts_a_live_grant_and_refuses_forged_or_stale_ones` exercises verification. Install/copy and unchanged-tree checks are long only. |
| `leo::lease_sync` `scoped_sync_restores_launch_after_a_build_change_long` | — | — | No routine coverage; long tier only. |
| `leo::lease_sync` `scoped_sync_updates_both_records_under_the_verified_lease_long` | — | 4.339 | No routine coverage; long tier only. |
| `leo::lock_cmd` `duration_expiry_waits_for_the_group_to_exit_after_sigterm_long` | 2.08 | 2.296 | Deleted CLI test; related long coverage: `leo::lease_acquire` `duration_expiry_waits_for_the_group_to_exit_after_sigterm_long`. |
| `leo::lock_cmd` `expires_counts_from_the_acquisition_long` | 1.627 | 1.684 | Deleted CLI test; related long coverage: `leo::lease_acquire` `the_owners_expiry_counts_from_the_grant_long`. |
| `leo::lock_cmd` `request_release_waits_for_the_segment_holder_long` | 2.07 | 2.213 | Deleted CLI test; related long coverage: `leo::lease_hold` `a_fill_is_attached_released_and_the_epoch_ends_clean_long`. |
| `leo::quiet` `on_off_auto_without_quiet_config_long` | 0.954 | 1.645 | No routine coverage; long tier only. |
| `leo::quiet` `status_describes_the_remote_override_and_thermals_long` | — | 3.405 | No routine coverage; long tier only. |
| `leo::quiet` `status_json_reports_the_remote_override_and_thermals_long` | — | 3.259 | No routine coverage; long tier only. |
| `leo::quiet` `thermal_samples_as_events_and_text_long` | 2.565 | 2.706 | No routine coverage; long tier only. |

#### Distribution tests (`leo::check_dispatch`)

These 31 multi-process scenarios run in the long CPU group only. Routine parsing, reconciliation and planning
tests do not reproduce the end-to-end dispatches. Names are unchanged except for the no-epoch case.

| Original | Before s | Long name |
|---|---:|---|
| `a_delayed_launch_is_fenced_then_rerun_here` | 14.173 | same |
| `a_disconnect_is_stopped_there_and_rerun_once_here` | 11.213 | same |
| `a_distributed_run_holds_a_host_a_only_grant_and_leaks_no_capability` | 12.738 | same |
| `a_failed_process_then_a_disconnect_fails_the_stage_with_its_evidence` | 13.019 | same |
| `a_finished_process_with_invalid_coverage_then_a_disconnect_fails_the_stage` | 12.998 | same |
| `a_lease_refused_on_host_a_fails_the_stage` | 12.095 | same |
| `a_local_payload_changed_after_a_warm_run_is_not_hidden_by_host_a` | 12.189 | same |
| `a_peer_out_of_step_is_not_dispatched` | 2.892 | same |
| `a_process_ended_by_a_signal_then_one_that_completed_then_a_disconnect_fails_the_stage` | 13.004 | same |
| `a_process_ended_by_sigterm_as_the_session_ends_fails_the_stage` | 12.376 | same |
| `a_queued_timed_exclusive_run_bounds_both_grants_and_this_host_runs_as_today` | 70.017 | same |
| `a_remote_abort_fails_the_stage_naming_host_and_missing_tests` | 10.305 | same |
| `a_remote_failure_fails_the_stage_naming_host_and_test` | 9.75 | same |
| `a_second_run_restages_what_does_not_verify` | 14.957 | same |
| `a_session_that_ends_otherwise_than_by_a_transport_loss_fails_the_stage` | 25.153 | same |
| `a_share_stopped_as_at_its_duration_is_lost_and_rerun` | 12.379 | same |
| `an_admission_timeout_runs_the_share_here` | 67.787 | same |
| `an_executable_the_audit_finds_stays_here` | 11.216 | same |
| `an_interrupt_leaves_nothing_on_either_host` | 12.377 | same |
| `an_unconfirmed_remote_stop_fails_the_stage` | 60.239 | same |
| `coverage_equals_a_single_host_run` | 10.117 | same |
| `doctored_results_fail_the_stage` | 11.216 | same |
| `events_that_do_not_read_fail_the_stage` | 11.217 | same |
| `low_memory_on_host_a_falls_back` | 5.551 | same |
| `missing_or_corrupt_fixtures_fall_back` | 7.207 | same |
| `nested_runs_fall_back` | 1.671 | same |
| `no_epoch_runs_todays_command_after_one_line` | 2.339 | `no_epoch_runs_the_exact_long_selection_here` |
| `test_overrides_cross_remapped_or_keep_the_executable_here` | 10.956 | same |
| `the_installed_executables_are_checked_not_only_their_records` | 7.106 | same |
| `the_remote_lane_runs_in_bounded_chunks_each_its_own_grant` | 11.13 | same |
| `uncertain_states_fail_closed` | 1.712 | same |

#### `leo-rank`

Long times are solo measurements of the original bodies on the revised fixtures. The two short cases restored
in full (`batched_verify_teacher_forcing_scores_every_text`,
`short_sessions_restore_clipped_aliases_and_evict_at_the_payload_budget`)
have no long copy. A repeated routine time refers to the same case, not another run.

| Original | Before s | Routine name or related coverage | After s | Long name, s if measured |
|---|---:|---|---:|---|
| `leo-rank` `nll::tests::prefill_batch_on_the_reduced_model` | 5.698 | `nll::tests::prefill_batch_controls_are_exact`, `nll::tests::prefill_batch_path_change_is_repeatable` | 0.877 + 1.450 | `_long` 3.651 |
| `leo-rank` `nll::tests::prefill_path_on_the_reduced_model` | 4.269 | `nll::tests::prefill_native_path_is_repeatable`, `nll::tests::prefill_own_path_is_exact` | 1.090 + 0.678 | `_long` 2.722 |
| `leo-rank::chat` `fixture_parse_cases` | 7.113 | same | 0.241 | — |
| `leo-rank::dspark` `a_joined_request_starts_inside_the_batched_call` | 9.223 | cf. `cold_batched_prefill_supplies_the_joint_dspark_cycle`, `a_new_request_joins_a_running_dspark_group` | 1.599 | `_long` 7.895 |
| `leo-rank::dspark` `alone_with_dspark_batching_is_spec_generate` | 5.291 | same | 1.291 | `_long` 4.343 |
| `leo-rank::dspark` `batched_dspark_is_the_models_batched_cycle` | 6.645 | cf. `cold_batched_prefill_supplies_the_joint_dspark_cycle` | 1.599 | `_long` 5.382 |
| `leo-rank::dspark` `batched_dspark_join_cancel_shrink` | 7.080 | cf. `cold_batched_prefill_supplies_the_joint_dspark_cycle`, `a_new_request_joins_a_running_dspark_group` | 1.599 | `_long` 5.780 |
| `leo-rank::dspark` `batched_verify_teacher_forcing_scores_every_text` | 2.488 | same | 1.509 | — |
| `leo-rank::dspark` `cold_batched_prefill_supplies_the_joint_dspark_cycle` | 3.808 | same | 1.599 | `_long` 2.315 |
| `leo-rank::dspark` `interleaved_requests_decode_as_alone` | 9.941 | cf. `interleaved_requests_equal_running_alone` | 0.697 | `_long` 8.217 |
| `leo-rank::dspark` `plain_sampled_decode_runs_on_the_gpu_with_the_lookahead` | 5.452 | same | 1.435 | `_long` 4.100 |
| `leo-rank::dspark` `serving_and_identity_dspark_decode_the_engine_path` | 5.680 | cf. `alone_with_dspark_batching_is_spec_generate` | 1.291 | `_long` 4.067 |
| `leo-rank::dspark` `serving_d5_samples_on_the_engine_path` | 5.034 | same | 1.279 | `_long` 3.626 |
| `leo-rank::dspark` `spec_switches_to_plain` | 5.205 | cf. `dspark_sequences_switch_to_plain_in_a_batch` | — | `_long` 3.693 |
| `leo-rank::dspark` `speculative_decode_runs_the_engine_path` | 5.291 | cf. `alone_with_dspark_batching_is_spec_generate` | 1.291 | `_long` 4.112 |
| `leo-rank::dspark` `throttled_requests_decode_the_unthrottled_tokens` | 64.591 | `paced_prefill_keeps_cache_and_tap_bits`, `throttled_requests_spec_*` | 1.469 | `_long` 50.865 |
| `leo-rank::dspark` `top_logprobs_keep_every_token` | 8.470 | cf. `top_logprobs_do_not_change_plain_batches` | 1.668 | `_long` 6.688 |
| `leo-rank::dspark` `verify_teacher_forcing_matches_decode_below_the_wide_tiles` | 3.417 | same | 1.592 | `_long` 2.129 |
| `leo-rank::interleave` `a_negative_priority_request_among_running_ones_equals_running_alone` | 12.613 | cf. `a_negative_priority_runs_ahead_of_the_running_requests` | — | `_long` 11.124 |
| `leo-rank::interleave` `batched_prefill_controls_are_bit_exact_to_serving_alone` | 7.121 | cf. `rank_prefill_batch_matches_model_cache_taps_and_original_capture` | 1.316 | `_long` 5.815 |
| `leo-rank::interleave` `four_at_once_batch_deterministically` | 11.624 | cf. `interleaved_requests_equal_running_alone` | 0.697 | `_long` 10.346 |
| `leo-rank::interleave` `interleaved_requests_equal_running_alone` | 8.612 | same | 0.697 | `_long` 7.326 |
| `leo-rank::interleave` `rank_prefill_batch_matches_model_cache_taps_and_original_capture` | 3.669 | same | 1.316 | `_long` 2.454 |
| `leo-rank::interleave` `sliced_prefill_keeps_the_cache_and_taps` | 8.349 | cf. `rank_prefill_batch_matches_model_cache_taps_and_original_capture` | 1.316 | `_long` 7.392 |
| `leo-rank::interleave` `stop_mid_batch_keeps_the_cache` | 3.443 | cf. `interleaved_requests_equal_running_alone` | 0.697 | `_long` 2.265 |
| `leo-rank::interleave` `top_logprobs_do_not_change_plain_batches` | 3.099 | same | 1.668 | `_long` 2.199 |
| `leo-rank::prefix` `a_partial_prefill_seeds_a_warm_child_that_survives_restart` | 5.621 | cf. `engine_memory_prefix_hit_matches_cold` | 0.533 | `_long` 4.236 |
| `leo-rank::prefix` `a_repeated_prompt_hits_ssd_after_a_reopen_as_it_hit_memory` | 5.506 | cf. `engine_memory_prefix_hit_matches_cold` | 0.533 | `_long` 4.239 |
| `leo-rank::prefix` `dspark_replay_only_reprimes_the_rings` | 4.741 | same | 1.346 | `_long` 4.133 |
| `leo-rank::prefix` `engine_restores_agreed_prefix_generations` | 7.440 | cf. `engine_memory_prefix_hit_matches_cold` | 0.533 | `_long` 6.170 |
| `leo-rank::prefix` `image_follow_up_keeps_one_tail_and_an_evicted_prefix_runs_cold` | 12.724 | cf. `vision_slices_clip_rows_at_the_slice_boundary`, `vision_prefix_hits_reuse_kv_without_rows` | 0.575 | `_long` 11.149 |
| `leo-rank::prefix` `image_hits_need_the_same_image_and_replay_as_the_model` | 11.221 | cf. `vision_slices_clip_rows_at_the_slice_boundary`, `image_keys_hit_only_the_same_image_past_its_start` | 0.575 | `_long` 9.612 |
| `leo-rank::prefix` `short_sessions_restore_clipped_aliases_and_evict_at_the_payload_budget` | 2.980 | same | 1.838 | — |
| `leo-rank::step_model` `vision_slices_anywhere_match_one_cold_call` | 5.955 | `vision_slices_clip_rows_at_the_slice_boundary` | 0.575 | `_long` 5.038 |

#### `leo-model`: DSpark

Names relative to the DSpark tests, including draft, sampling and verification. The 200-seed or 200-batch
distribution tests moved unchanged alongside the larger statistical tests; short cycles still check mechanics.

| Original | Before s | Routine name or related coverage | After s | Long name, s if measured |
|---|---:|---|---:|---|
| `sampled_cycle_mechanics` | 4.797 | same | 1.35 | `_long` |
| `adaptive_sampled_mechanics` | 4.161 | same | 2.379 | `_long` |
| `step_batch_b1_is_step` | 4.821 | same | 1.339 | `_long` |
| `batched_greedy_mechanics` | 4.813 | same | 2.425 | `_long` |
| `step_batch_splits` | 4.812 | same | 1.227 | `_long` |
| `batched_adaptive_depth` | 4.549 | same | 2.416 | `_long` |
| `join_mechanics` | 4.553 | same | 1.455 | `_long` |
| `ragged_core_matches_each_stream` | 12.243 | same + `ragged_core_matches_each_stream_aligned_and_threshold` | 1.348 + 1.258 | — |
| `ragged_index_matches_per_stream` | 10.014 | same + `ragged_index_matches_per_stream_aligned_and_threshold` | 0.977 + 0.915 | `_long` |
| `batched_sampled_drafts_follow_q` | 11.455 | same | 2.412 | `_long` |
| `kernel_matches_mlx_reference` | 2.519 | same | 1.683 | — |
| `probs_timing` | 5.108 | cf. `probs_matches_plain_rule` | — | same |
| `adaptive_greedy_matches_plain` | 4.902 | same | 2.921 | `_long` |
| `cycle_replays_reference` | 6.394 | same + `cycle_replays_reference_d1`, `cycle_replays_reference_keep` | 2.385 + 1.446 + 1.761 | `_all` |
| `sampled_cycle_mechanics_r3_r4` | 5.027 | same | 1.613 | `_long` |
| `sampled_distribution_trimmed` | 31.636 | cf. `sampled_cycle_mechanics` | — | same |
| `sampled_distribution_r3_r4_trimmed` | 37.879 | cf. `sampled_cycle_mechanics_r3_r4` | — | same |
| `sampled_distribution_batched_trimmed` | 53.006 | cf. `batched_greedy_mechanics` | — | same |
| `sampled_distribution_joined_trimmed` | 15.183 | cf. `join_mechanics` | — | same |
| `wide_core_matches_chained_blocks` | 35.929 | same + `wide_core_matches_chained_blocks_token_compression`, `wide_core_matches_chained_blocks_top_k`, `wide_core_matmul_matches_chained_blocks`, `wide_core_matmul_matches_chained_blocks_token_compression`, `wide_core_matmul_matches_chained_blocks_top_k` | 1.133 + 1.035 + 1.068 + 1.374 + 1.261 + 1.308 | `_all` |
| `rollback_and_reverify_across_the_grouped_threshold` | 6.994 | same + `rollback_and_reverify_two_rows`, `rollback_and_reverify_tiles` | 1.143 + 1.211 + 1.161 | — |
| `wide_blocks_keep_the_prefix_bits` | 19.201 | same + `wide_blocks_keep_the_prefix_bits_token_compression`, `wide_blocks_keep_the_prefix_bits_top_k` | 1.988 + 1.527 + 1.551 | — |
| `cycles_replay` | 4.211 | same | 0.982 | — |
| `prime_rebuilds_primed_rings` | 1.552 | same | 0.431 | — |
| `harness_reads_the_bundle` | 0.207 | same | 0.214 | — |
| `harness_assertions_bite` | 0.178 | same | 0.148 | — |
| `pick_consistency_batch_and_determinism` | 5.899 | same | 0.766 | — |
| `prepare_batch_matches_prepare_with` | 5.885 | same | 2.212 | — |
| `verify_batch_matches_each_stream` | 7.073 | same | 1.143 | — |

`dspark::tests::two_rank::two_rank_step_batch` (new on 2026-12-22, 0.94-1.11 s in three runs; on 2026-12-23, with
repeated weights beside a full-size segment, 2.32 s, then 1.23-1.48 s in five; each alone in its process; all three
slots) runs `Cycle::step_batch` on two ranks, two processes that exchange real data over a socket: one ragged verify
of a greedy and two sampled requests with the draft's own drafts, rejected and accepted, and the next batched draft.
Its `_long` case (7.7-8.1 s in three runs; on 2026-12-23 17.5 s, then 10.0 s twice) takes seven requests through three
steps with forced and natural drafts, different accepted counts, a clamped block and a request that ends and is
refused. `_full_windows` (long; 5.8-12.9 s in five runs on 2026-12-24) takes eight requests whose windows are full from
the first verify on through two steps, 32 rows and then 26 of seven streams, and expects no pack on the tensor unit, and since
2026-12-25 the index queries' product there (one request has 1,100 tokens; 8.2 and 13.0 s in two runs, before 8.3 and 8.7);
`_long` has streams that still fill theirs and expects one per layer. All compare
every collective and every step's outcome between the ranks and invoke `two_rank_child` explicitly; the ignored child
is a fixture, not a standalone long test.

#### `leo-model`: batch, decode, kernels and prefill

Split and long names are relative to the original module. The `_three` cases preserve the old three-step grids
alongside the existing larger-cache `_long` tests.

| Original | Before s | Routine name or related coverage | After s | Long name, s if measured |
|---|---:|---|---:|---|
| `batch::index::tests::batched_index_matches_token_step` | 20.655 | same | 0.500 | `batched_index_matches_token_step_three` 0.945 |
| `batch::tests::batched_attn_matches_loop` | 10.744 | same | 0.581 | `batched_attn_matches_loop_three` 1.853 |
| `batch::tests::decode_batch_rows_are_alone` | 5.152 | same | 0.813 | — |
| `decode::tests::full_step_matches_refs` | 5.541 | same + `decode_across_window_edge` | 0.692 + 0.622 | `full_step_matches_refs_130` 8.230 |
| `kernels::dspark_draft::tests::head_rows_kernel_matches_head` | 4.380 | same | 0.494 | `head_rows_kernel_matches_head_long` 0.707 |
| `kernels::dspark_verify::ffn::tests::dispatch_equals_per_slot_band` | 0.536 | same + `dispatch_equals_per_slot_band_wide` | 0.240 + 0.265 | `dispatch_equals_per_slot_band_long` 0.506 |
| `kernels::moe_grouped::tests::grouped_rows_matches_rows` | 1.778 | same + `grouped_rows_matches_rows_draft` | 0.318 + 0.843 | `grouped_rows_matches_rows_long` 1.488 |
| `prefill::attn::tests::core_and_half_match_omlx_bundle` | 23.035 | same | 0.412 | `core_and_half_match_omlx_bundle_long` 2.394 |
| `prefill::batch::tests::one_part_equals_prefill` | 5.346 | same | 0.961 | `one_part_equals_prefill_long` 3.136 |
| `prefill::batch::tests::parts_match_solo` | 5.320 | same | 1.239 | `parts_match_solo_long` 3.936 |
| `prefill::batch::tests::part_moe_across_paths` | 6.845 | same | 0.272 | `part_moe_across_paths_long` 1.867 |
| `prefill::pipeline::tests::pipeline_matches_sequential` | 9.664 | same + `pipeline_matches_sequential_tensor_tail` | 1.569 + 1.421 | `pipeline_matches_sequential_all` 13.349 |
| `prefill::pipeline::tests::carried_reads_feed_the_next_run` | 5.119 | same | 1.411 | `carried_reads_feed_the_next_run_long` 3.579 |
| `prefill::pipeline::tests::spans_match_manual_chunks` | 9.924 | same + `forced_spans_match_manual_chunks` | 1.585 + 1.825 | `spans_match_manual_chunks_long` 5.512 |
| `prefill::pipeline::tests::image_rows_route_by_bias_vl_across_chunks` | 4.738 | same | 1.030 | `image_rows_route_by_bias_vl_across_chunks_long` 2.358 |
| `load_reduced_model` | 4.132 | same | 0.943 | — |
| `prefill::ffn::tests::matches_omlx_bundle` | 2.929 | same | 0.665 | — |
| `prefill::ffn::tests::nax_matches_stock` | 4.209 | same | 0.731 | — |
| `prefill::ffn::tests::image_rows_route_by_bias_vl` | 3.233 | same | 0.835 | — |
| `kernels::prefill_attn::attn::tests::attention_matches_omlx_bundle` | 6.984 | same | 0.779 | — |

#### `leo-model` blocks and probes, `leo-mlx`, `leo-weights` and `leo-tp`

The split verification cases retain all widths. MoE preserves the serial random sequence; the holder test checks
the same client exit at 1 s in the routine suite and at 10 s in the long tier.

| Original | Before s | Routine name or related coverage | After s | Long name, s if measured |
|---|---:|---|---:|---|
| `leo-model` `blocks::tests::full_lookback_matches_cold_on_serving_slices` | 12.657 | `full_lookback_matches_cold_on_activation`, `full_lookback_matches_cold_on_aligned_slices`, `full_lookback_matches_cold_on_partial_slices`, `full_lookback_preserves_prefix_on_split_slices` | 1.000 + 1.352 + 0.636 + 1.092 | `_long` 7.905 |
| `leo-model` `blocks::tests::bounded_replay_preserves_global_prefix` | 4.96 | `bounded_replay_preserves_global_prefix`, `bounded_replay_preserves_partial_prefix` | 1.210 + 1.031 | `_long` 3.116 |
| `leo-model` `blocks::tests::replay_with_spans_matches_cold` | 4.092 | `replay_with_spans_matches_cold`, `replay_with_spans_in_suffix_matches_cold` | 1.244 + 1.102 | — |
| `leo-model` `blocks::tests::dspark_start_and_join_from_replayed_taps` | 3.08 | same | 0.905 | — |
| `leo-model` `probe::verify::tests::rows_and_tiles_agree_at_every_r` | 9.631 | `rows_and_tiles_at_125`, `rows_and_tiles_at_300`, `rows_and_tiles_at_1101` | 1.436 + 1.359 + 1.310 | — |
| `leo-model` `probe::verify::tests::heads_run_and_advance_the_cache` | 3.475 | `greedy_head_advances_the_cache`, `sampled_head_advances_the_cache` | 1.084 + 1.068 | — |
| `leo-model` `probe::stages::tests::stages_run_at_r1_r8_and_r32` | 5.986 | same | 0.895 | — |
| `leo-mlx::moe_nax` `matches_mlx_odd_k_steps` | 4.653 | same | 0.380 | — |
| `leo-mlx::moe_nax` `matches_mlx_sparse` | 7.484 | same | 0.625 | — |
| `leo-mlx::moe_nax` `matches_mlx_tile_boundaries` | 16.884 | same | 0.545 | — |
| `leo-mlx::moe_nax` `matches_mlx_uniform_and_hot` | 18.269 | `matches_mlx_uniform`, `matches_mlx_hot` | 0.633 + 0.618 | — |
| `leo-mlx::moe_nax` `pick_matches_former_db_picks` | 14.897 | same | 1.039 | — |
| `leo-weights::shm` `holder_ttl_bye_client_exits_3` | 10.172 | same | 1.121 | `_long` 10.144 |
| `leo-tp::all_sum` `sums_lines_and_doorbells_for_1_to_32_messages` | 5.156 | same | 1.061 | — |

### Earlier integrated checks (2026-12-22)

Single `tools/check.sh` runs on host-b, not controlled comparisons: the test mix, runner and host load changed.

| Condition | Test phase wall | Timeouts |
|---|---:|---:|
| Before the Metal cache changes in §3 | 353 s | 14 |
| CPU and GPU groups not overlapped, host load average 18–45 | 312 s | 8 |

### Measured on the final tree

| Date and method | Throttle / host load average | Tests | Test phase / whole | Slowest | Lowest available |
|---|---|---|---|---|---|
| 2026-12-22 08:09 UTC, `tools/check.sh`, previous warm build | None / about 18 on 30 cores | 2,075 passed, no timeout or retry | 131 s / 229 s | 3.352 s | 167.25 GB |
| 2026-12-22 09:06 UTC, `tools/check.sh`, final warm build | None / about 19 on 30 cores | 2,079 passed, no timeout or retry | 133 s / 244 s | 3.183 s | 166.09 GB |
| 2026-12-22, `tools/check-long.sh` | None / host-b 22.82 → 16.88 | 376 passed | 2,225 s whole | Not measured across both groups | Not sampled |

The final routine check ran on host-b at 09:06–09:10 UTC with other work on the host. From the script's stage
 timers: format 1 s, tools tests 42 s, production feature and epoch gates 1 and 6 s, production and workspace
clippy 14 and 11 s, build 32 s, fixture preparation 0 s. The **133 s test phase** was 3 s of doctests and 130 s
of nextest including waits, staging (0.5 s) and three-worker warm-up (3.8 s). GPU lock and memory waits were both 0 s.
The minimum available memory is from the holder's 50 ms samples.

From the two JUnit reports (spans overlap; sums are individual test seconds):

| Group | Tests | Span | Sum |
|---|---:|---:|---:|
| CPU | 1,136 | 32.4 s | 305.9 s |
| GPU, three slots | 943 | 124.9 s | 357.7 s |

The slowest test was `leo-model` `dspark::tests::adaptive_greedy_matches_plain`. The next four took
3.126, 2.954, 2.923 and 2.786 s.

The long check ran at 08:15–08:52 UTC under a committed epoch with matching synced installs. The CPU group
(nextest `long`) passed 169/169 in 174.926 s, overlapping the GPU group (`gpu-group`), 207/207 in 2,191.3 s.
The scanner selection and results agreed: every selected test ran once. No fallback, lost or refused share,
rerun, outstanding grant or queued ticket. Throttle was off before and after. From the process and admission
records (counting completed grants, not adding planned chunks to admissions):

| Host | GPU tests / processes / grants | Process seconds | Load average, 1 min |
|---|---|---:|---|
| host-b | 106 / 106 / 106 | 2,176.4 | 22.82 → 16.88 |
| host-a | 101 / 101 / 101 | 1,579.5 | 1.18 → 1.28 |

Staging to host-a took 11.7 s for about 2,799 MB. Load samples bracket the run on host-b and cover preflight
to completion on host-a.

The long check above preceded the move of scoped expiry to check-long (377 selected now, including 170 CPU
tests) and the restoration of full timeouts and sample counts. On 2026-12-22 all 31 affected CPU long cases
passed a focused nextest run in 17.920 s. This is not another timing of the whole suite.

## 8. Standalone focused GPU tests

Run from the workspace on the build host. `leo-check test` uses libtest, not nextest; the routine 5 s ceiling
does not apply. Select one package and one libtest target:

```sh
tools/gpu-test.sh -p leo-model --lib kernels::moe_grouped
tools/gpu-test.sh -p leo-model --lib -- dspark::draft::batch
tools/gpu-test.sh -p leo-weights --test leased
```

Give one optional Cargo filter before `--`, or filters and libtest options after it (`--exact`, `--skip NAME`,
`--nocapture`, `--show-output`, `--test-threads N`). No doctests or ignored-test modes, even `--ignored --exact`:
a name alone cannot distinguish a one-host check from a two-host or timed test. Use `tools/check-long.sh` for
marked tests or an explicit lease with the required scope. A focused run replaces neither the full nor the long check.

**Preparation.** The wrapper builds `leo-check` first, even for an unrelated target. Under a committed epoch it
holds `timed.lock` shared for that build. The runner takes a fresh shared hold before checking status and keeps
it through Cargo build and listing, staging, cache maintenance and writing the plan. A stalled transfer can
therefore delay timed-exclusive work for up to 600 s for a helper copy or 1800 s for a staging send.

The runner releases the shared hold **before queueing**: an older timed-exclusive request could otherwise wait
for the shared hold while the focused ticket waits behind it. An inherited timed hold without a lease is refused.
Under an enclosing lease verified to hold this host, the wrapper and runner take no new timed lock and Cargo runs
here under that grant. With no epoch, Cargo also runs here; unknown state fails closed. A pin to another host
rules out either local path.

The runner takes a private snapshot of `leo-check` before Cargo builds the target. Status, admission and local
verification by `leo-check` use its own client, not `leoctl` on PATH. The local recorded install must still verify
for a peer run. The peer needs the same synced build, its own recorded state directory, and the audit and fixtures
of §4. It verifies grants with its installed tools. No install or sync is performed.

For `gpu-test: host-a not eligible: the audit keeps <key> here: … holds the workspace path`, see §4, “Audit”.
The focused runner shortens the embedded string; `leo-check audit --workspace DIR BIN` gives the full finding.

**Staged tree.** Tracked files and untracked, non-ignored files travel as they are on disk. Ignored files and
`target/` stay out. An untracked file over 16 MiB or a total over 64 MiB rules out the peer; the message names
the file, size and limit. The tree id covers paths, file hashes and executable bits, and link targets, not whether
Git tracks a file. Each staging attempt compares the build inputs with the pre-build inventory: package and
build-script inputs, Cargo and toolchain configuration, or the whole tree if the scope is uncertain. An addition,
deletion or edit in that scope rules out the peer and is named; rerun after edits finish. Unrelated edits (for
example to notes outside the packages) travel with the new revision. The executable must match its hash from
before listing, and the entire captured tree must match that attempt's inventory. Local capture races can retry
before sending, never after. Only the verified snapshot is sent. After publication the cache line on stderr
summarizes pruning or explains why it was skipped. A SIGKILL while queued leaves the staged revision pinned
until manual idle `remote gc` (see §4).

**Placement.** A host is eligible only with at least the 24 GB floor available at preflight. The same function
computes floor plus peak for either host. Peaks are declared in the tests and known only at their turns. To leave
room for the largest declaration a focused run can reach, the runner prefers 23 GB above the floor (47 GB total).
This is a preference, not an entry requirement. If neither reaches it, the runner offers the host with more
available memory, or both on a tie. A sole eligible host can run. The runner reconsiders the candidates after
staging, including any new inventory reading. If staging fails, an eligible, unpinned build host can still run.

When both are candidates and free, the peer goes first: the build host also serves routine checks and work that
can only run there. `--host NAME` pins the run; use it only for inputs that exist on one host. A pin is binding,
not a preference. A build-host pin probes the peer read-only and says when it was also eligible at preflight.
Without a verified helper there the inventory is unknown; the runner does not install one just for this notice.
An ineligible pin or no eligible host gives exit 75, without queueing.

The runner prints both preflight readings, every exclusion and why, then the candidates in queueing order. The
placement line names the verified host and, for a single candidate, why it was the only one. These lines are also
in `report.txt`. `--timeout SECONDS` bounds admission only (1–86400, default 1800). An admission timeout gives
exit 75, never an attempt outside the queue. The earlier wait for the shared timed lock has no timeout; a signal
ends it. The runner announces the wait and repeats the notice every minute.

`leoctl status` lists waiting requests in order with candidate hosts and timed mode, then the chosen host on a
one-of grant. A one-of request waits behind any older all-host request. A raw `cargo test` takes the GPU test lock
without joining this queue and can delay queued work; prefer the focused entrypoint for standalone GPU tests.

Once admitted, the runner starts a fresh libtest process for each selected name (`--exact`), one at a time under
one grant, even with `--test-threads N`. Broad filters pay for repeated startup and fixture loads. In return, a
previous test's retained fixtures cannot crowd out the next one, and a refusal ends only that process. The runner
records the test as **not run** (`refused` in `gpu-results.json`), continues with the remaining names and returns
75 for a memory refusal alone. A test failure still takes precedence (101). Neither is retried.

**Cached fixtures.** After the last of these processes, passed, failed or refused, the runner on the granted host gives
that host's cached model fixtures back to the kernel's inactive list, once per run and before the grant ends (§1,
"At the end of a run", with its bound and its line in the output). It first proves that its lease holds that host's GPU
lock. This does not cover:

- a run that is interrupted, killed or lost, or whose lease expires during the tests: its fixtures stay on the active
  list until a later run on that host ends, and nothing watches for it;
- a run nested under an enclosing lease, where Cargo runs directly: the fixtures are the outer lease owner's
  responsibility, who may need them for the next step;
- no epoch, or plain `cargo test`: Cargo runs the tests, and their process has released the lock when it returns.

A test can wait for the GPU lock, never for memory: a resident segment's users may need that lock or grant.
Each turn and fixture load checks the declared bytes plus 24 GB immediately, including in a rank child under
its parent's hold. Memory can change while queued: the check on the granted host is authoritative. A shortage
prints available and needed GB and any resident segment. The runner also reports the other host's preflight
reading. It never migrates or reruns the test; `--host` can deliberately select the other host for a **new**
attempt. Plain Cargo reports an abnormal exit for the whole binary; its remaining tests do not run. See
[GPU tests' memory](ops.md#gpu-tests-memory).

The runner checks results against the selected names. An expired lease exits 124; a signal exits 128 plus the
signal number. Look under `target/gpu-test/` in the printed work directory for the output, report and results.

**Workspace eligibility.** `tools/gpu-test.sh --eligibility DIR...` builds the wrapper's own helper as usual.
For a read-only check with no build, use `target/debug/leo-check test --eligibility DIR...`. Supply workspace
roots on the build host under a committed epoch, outside a lease. The runner reads the trees without building
or running anything from them. It takes no timed lock or lease, creates no work directory and does not save
hashes, bootstrap a helper, transfer files, prune or use a GPU. Without a verified copy of this helper on the
peer, the inventory is unknown. Without an epoch or inside a lease there is no new admission to assess (exit 75).

For each worktree, standard output has two JSON lines, peer first and build host second: canonical path, host,
file counts, untracked bytes and tree errors, PATH and recorded-install checks, fixture state, available bytes,
eligibility, reasons and ordered candidates. A host omitted only for headroom is still eligible. The summary on
stderr counts worktrees eligible on the peer. This does not check binary audit findings, test overrides or
capture races, and does not predict which GPU will be free.

## 9. The short vision gate

`tools/check-vision.sh` is a short regression gate for image-input work. It does **not** replace `tools/check.sh`,
which runs before every merge.

It runs, in order, and stops at the first failure with a nonzero exit (no later stage can mask it; the timing summary
is printed also after a failure):

1. `cargo fmt --all --check`;
2. `cargo clippy --workspace --all-targets --locked -- -D warnings`;
3. nextest, then `cargo test --doc` for leo-engine, leo-server and leo-shm: scheduling and prefix cache, the HTTP
   API, and HF conversion (which drops `vision.*` tensors). All three are in `tools/check-run.sh`'s CPU list, so no
   GPU is involved;
4. the test executables of the rest of the workspace are built and listed, then
   - every test target of `leo-weights` (the weight loader and shm tests; a GPU crate) runs whole through
     `tools/gpu-test.sh -p leo-weights (--lib | --test NAME)`, in its own stage; none found fails the gate;
   - leo-rank's `codec` target (the tokenizer and the streaming detokenizer) runs whole through
     `tools/gpu-test.sh -p leo-rank --test codec`, also in its own stage;
   - a test target of any other crate whose name contains the word `vision` (`tests/vision.rs`) runs whole; in every
     other target the cases whose names contain the word `vision` (not `revision`) run exactly, as
     `-- --exact NAME...`. Both go through `tools/gpu-test.sh` (§8), or plain `cargo test` for a crate of the CPU list.
   With no match it prints one line saying so and passes. A failing build or listing fails the gate, and so does a
   match in a binary target, which the focused runner cannot select.

Skipped against the full check: the tools' Python tests, the production feature gate and leoctl unit test stage,
all other tests of the GPU crates and the full GPU warm-up. Neither routine gate runs `tools/check-long.sh` or the
two-Mac regression gate (`leoctl run -- regression`).

`tools/check-lock.pl` protects the whole gate (one check at a time; exit 75 if busy, or queue with
`LEO_CHECK_WAIT=1`). The inner part requires `check-lock.pl --verify`. `tools/timed-lock.pl` holds the timed
lock shared for each Cargo and `--list` command separately. Both wait by polling and repeat their message every
minute. Stage times include these waits. The gate holds no
timed lock around `tools/gpu-test.sh`: the focused runner protects its own preparation and must be free to
release timed before queueing (§8). Under a lease the timed wrapper verifies inherited timed authority, and the
focused runner verifies that the grant holds this host before running here.
