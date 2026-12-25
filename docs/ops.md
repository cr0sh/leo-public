# Leo operations

How to install, lock, hold weights, run, serve, stop and accept Leo on the two Macs. Design: `docs/design.md`;
conventions: `AGENTS.md`.

Paths (crate `leo-paths`; an XDG variable counts only when set, non-empty and absolute):

| What | Where |
|---|---|
| config | `$LEO_CONFIG`, else `${XDG_CONFIG_HOME:-~/.config}/leo/leo.toml`; `leoctl --config P` sets it for leoctl and its children. `clickhouse-password` sits beside it. |
| data `<data>` | `${XDG_DATA_HOME:-~/.local/share}/leo/`: reference bundles `<kind>/<sha>/` (tests/refs.lock), `workloads/`, `prefix-cache/`, `shm/manifest-*.tsv`, the reduced test model `models/dsv41-reduced/tp2-random` |
| state `<state>` | `${XDG_STATE_HOME:-~/.local/state}/leo/`: `runs/`, `launch.json`, `service.json`, `quiet.json`, `install.txt` (the sync record), the guarded names `lock` and `dfly2-lock`, `gpu.lock`, `timed.lock{,.gate}`, the lease epoch's directories (docs/leases.md section 2) |
| build cache | `${XDG_CACHE_HOME:-~/.cache}/leo/`: leo-mlx-sys's MLX build and its downloads |

Measurements were made on two Mac Studio M5 Ultra; each gives its date and conditions and describes the build of that
date. Results marked QET come from an earlier exactness test on another corpus; the gate is now `regression`
(docs/design.md section 5). Run directories are named `<state>/runs/<UTC stamp>-<label>/`.

## 1. Machines

The hosts are configured in leo.toml (`[[hosts]]`: name, SSH alias, en4 address, RDMA devices; `lock_host`). This
document calls them host-a and host-b; the example addresses are leo.example.toml's.

| Host | en4 address | en3 address | Role |
|---|---|---|---|
| host-a | 10.0.0.1 | 10.0.1.1 | rank 0; HTTP server (127.0.0.1:18080), control listener and JACCL coordinator on en4 |
| host-b | 10.0.0.2 | 10.0.1.2 | rank 1; build host, lock host (`lock_host`), `leoctl`, `ssh -L` forward to rank 0's HTTP port |

- `lock_host` (required, top level) names the `[[hosts]]` entry that admits leases and coordinates the weight hold, e.g.
  `lock_host = "host-b"`. A Mac is the lock host when one of its interfaces owns that host's `addr` (no host-name
  matching). The lock commands (`acquire`, `status`, `request-release`, `segment`), `leoctl hold` and the
  cooperative `leoctl serve` refuse elsewhere, naming the lock host. Every leoctl command that reads leo.toml
  refuses a config without the key (exit 1), with a message naming it.
- `[hold] serve_ttl_s` (required by the cooperative `leoctl serve`, no default) is the TTL in seconds of a weight hold
  it starts (section 4); `leo.example.toml` sets 43200. Without the key it refuses at start (exit 1).
- Two TB5 cables: `rdma_en4` and `rdma_en3`, each with a per-device limit of 3 QPs. The default JACCL device list
  is `rdma_en4,rdma_en3`. JACCL stripes collectives of at least 258,560 bytes per rank (one row of its logits) across both
  links; smaller messages use the first-listed link, en4. TpAllSum takes the same list: on each link its own QP and
  keep-alive QP; en4 carries LL messages (fused kernels, short sums), en3 the dense rows of sums of `TPC_DENSE_MIN` rows
  or more (docs/kernels.md, "TpAllSum on two links"). This is 6 QPs per Mac (3 on en4, 3 on en3); one runtime launch at a
  time. TpAllSum's init sends a probe message on each link and fails, naming the device, when one does not arrive in
  10 s (a missing en3 alias, below). If macOS recreates a `bridge0` over a Thunderbolt interface, leave it as it is.
- The en3 aliases are lost on reboot. Re-add them on host-b with (your addresses, a /30 per link):
  `sudo ifconfig en3 alias 10.0.1.2/30; ssh -t <host-a alias> 'sudo ifconfig en3 alias 10.0.1.1/30'`.
- Reach host-a by its en4 alias (`ssh <host-a alias>`), never by link-local addresses.
- host-a needs no compiler: build and install on host-b, copy to host-a with `leoctl sync`.
- Keep ≥ 24 GB available on host-b (the launch preflight refuses below it). A running server has a floor of its own on
  both Macs, leo.toml's `[memory] floor_gb` (default 16 GB, section 8): it refuses a prompt whose prefill would take
  memory below that (section 6).
- Both Macs have a 64-core GPU and 256 GB of memory, and run with `iogpu.wired_limit_mb=237568` and
  `iogpu.disable_wired_collector=1`. A reboot resets both; set them again (section 9).

## 2. Build and install

For a first installation follow the [README](../README.md#install), which also covers enabling RDMA, the link addresses and
the weights. This section has the details.

Prerequisites on the build Mac (host-b): Xcode with the Metal toolchain (`xcrun metal`), CMake, Rust (rustup)
and, for checks, cargo-nextest ≥ 0.9.152 (`cargo install cargo-nextest --locked`). Host-a needs no compiler.

```sh
tools/check.sh                       # fmt, tools tests, production feature gate and unit tests, clippy, build, doctests, nextest
tools/install.sh                     # cargo install --locked --path crates/leo + alias symlinks (CARGO_BUILD_JOBS=6)
mkdir -p ~/.config/leo && cp leo.example.toml ~/.config/leo/leo.toml   # first install only; edit hosts, lock_host, paths
# first install, with no epoch (see below for sync under an epoch):
leoctl sync
leoctl epoch plan
leoctl epoch begin --frozen
leoctl hold --ttl 43200             # own session; wait until ready before serving
leoctl serve                       # separate session on the lock host
```

- **MLX.** leo-mlx-sys's build.rs builds MLX 0.33.0 from the pinned source as a static library (with JACCL) into
  `~/.cache/leo/mlx/0.33.0-<key>` the first time (sha256-checked downloads in `~/.cache/leo/downloads/`; seed them
  there to build offline); later builds and other worktrees reuse it. `mlx.metallib` is embedded in every binary that
  links MLX (`leo` and the test binaries) and loaded from memory: nothing MLX lives next to an installed binary.
- **One executable.** `leo` is the multicall executable; `leo-rank`, `leo-shmd` and `leoctl` are relative symlinks to
  it in the same directory (`leo-rank -> leo`), and the name a process is started by picks the tool (also
  `leo rank|shmd|ctl ARGS`). Ranks are started through the alias path, so `ps` shows `<dir>/leo-rank ...`; the weight
  holders are `leoctl hold` on host-b and `<dir>/leo lease-hold ...` on host-a. The build ID is the sha256 of the
  whole `leo`: a change to any tool, leoctl alone included, needs a sync and starts an empty prefix cache (section 6,
  "Prefix cache"). The first start of a newly copied `leo` takes about 1.3-1.5 s, comparable to the separate leo-rank
  executable's first start; later starts stay under 9 ms (host-b, 2026-12-11, command timing without GPU work, 3 fresh
  copies each, in the 80 W quiet hours). `leoctl sync` pays it on each host with its `--help` check of the copy.
- **Install.** `tools/install.sh` runs `cargo install --locked --path crates/leo --root <root>` and points the three
  aliases at `<root>/bin/leo` (tools/link-aliases.sh), then runs each alias's `--help` and `codesign -v` on `leo`.
  `<root>` is `--root DIR` (relative to the caller's directory), else `$CARGO_INSTALL_ROOT`, else `$CARGO_HOME`,
  else `~/.cargo`; it is always passed to cargo, so an `install.root` in a cargo config is not used (pass `--root`).
  Other arguments go to cargo (e.g. `--force`). `~/.cargo/bin` must be on `PATH`. cargo writes `leo` to a staging
  file and renames it into place, and each alias is replaced by a rename of a fresh symlink, so running ranks and
  holders keep their inode and the three names switch to the new build together (a name that is a directory is
  refused before the build). An earlier install's separate `leo-rank`, `leo-shmd` and `leoctl` files are replaced by
  the symlinks the same way; cargo's install record keeps listing them under the old packages
  (harmless). **Never `cargo uninstall leo-rank leo-shm leoctl`**: cargo deletes the names it recorded for
  them, which are now the alias symlinks, and leaves no tools until the next `tools/install.sh`.
- **Config.** `~/.config/leo/leo.toml` (above; `leo.example.toml` in the repo is the template). After editing it,
  run `leoctl sync`: the launch preflight refuses a config that changed since the last sync.
- **`leoctl sync`** (no workspace needed): takes `leo` next to the `leoctl` on this Mac's `PATH` (it must resolve
  to a regular executable and have the three relative alias symlinks, else it names `tools/install.sh`), hashes
  it and the config, and copies `leo` alone to the dir of `leoctl` on each other host's `PATH` (`command -v`), else
  `~/.cargo/bin`, with
  `rsync` (renamed into place: a running rank or holder keeps its inode). There it checks the copy's sha256, points
  the three aliases at `leo` (a fresh symlink renamed over each name, replacing a regular file left by an older
  sync) and runs each alias's `--help`; the config goes to the other host's config path. Only then it writes each
  host's record `<state>/install.txt`: `format: 3`, `synced`, `by`, the host's `data` and `state` dirs, and the lines
  `file leo` and `file config`, each with its sha256, size, mtime and absolute path (the alias paths are `leo`'s
  siblings). Its `--json` event `synced` has `build_id` (leo's sha256), `synced`, `by`, `hosts` and `installs` (per
  host: `host`, `data`, `state`, the path of `leo` and of each alias, and `config`). Exit codes: 0; 5 missing en4
  alias; 1 other. Every ssh that `leoctl` runs refuses an unknown or changed host key, whatever the ssh config
  says: before the first sync, run `ssh <alias>` to each other host once and accept its key only if the
  fingerprint matches the one read on that host itself (`ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`).
  A sync that fails part-way leaves the old record naming a `leo` whose size or mtime changed, so launches
  refuse until a sync succeeds.
- **Launch preflight.** `run`, `serve` and `hold` read every host's record and refuse with exit 4 (naming
  `leoctl sync`) when the record is of the old three-binary format, an alias next to `leo` is not a symlink to `leo`
  (e.g. an older sync replaced them with regular files), the sha256 of `leo` (the build id the ranks compare in their
  Hello) or of the config differs between hosts, or `leo`'s or the config's size or mtime changed since the sync (a
  `cargo install` or a config edit afterwards). Ranks and holders run each host's recorded paths, so a remote
  `PATH` does not matter. `stop`, `status` and `quiet` only read the records (a missing or old-format record is exit
  4 naming `leoctl sync`).
- **First install:** before running the sequence above, freeze and drain both hosts ([leases.md, section 6](leases.md#6-freeze-and-drain)).
  With no epoch, sync bootstraps the install, then a ready plan and `begin --frozen` enable leases
  ([section 7](leases.md#7-begin)). Both hold and serve need the committed epoch.
- **Sync under a committed epoch:** `leoctl acquire --hosts all --timed exclusive --timeout 1800 --duration 300 --
  leoctl sync`, as the session's first command. Bare sync refuses (75). The acquire needs the anchors' records
  (format 3 and verifiable remote executable), not a launch-ready match with the new local build or config,
  so an install or config update can be synced there. Record `install.txt` before and after. See
  [sync and install under an epoch](leases.md#136-sync-and-install-under-an-epoch) for an interrupted sync.
- **Release dirs on PATH.** Before syncing from a worktree build directory, session scripts
  run `tools/link-aliases.sh DIR`: it links the three aliases to `DIR/leo` and refuses a dir without `leo`, or with a
  separate `leo-rank`, `leo-shmd` or `leoctl` newer than `leo` (stale files from both layouts); arm dirs of a
  revision from before the multicall executable pass with `--allow-old` and keep their three separate binaries, but
  no session under a lease can sync them.
  Session scripts sync with the `leoctl` found on the caller's `PATH` and refuse unless it is an alias symlink
  to `leo`. For a planned end or rollback see [leases.md, section 8](leases.md#8-end-rollback-and-damaged-states).

## 3. Leases

Every timed or two-Mac run on the lock host uses
`leoctl acquire --hosts all --timed exclusive --timeout S --duration S -- CMD...`, adding
`--shm attach` for compatible resident weights. Use the smallest scope that safely holds the work;
[section 13.1](leases.md#131-acquire) lists all flags. A remote grant does not dispatch a bare command:
the command starts on the lock host and sends work through `lease-exec`.

```sh
leoctl status            # epoch, grants, queue, segments, service and prefix cache; human summary on stderr
leoctl status --json     # one status object on stdout (section 11)
leoctl request-release   # ask the holders to release; waits for the advertisements to go
```

With no epoch, only `epoch`, `sync`, `stop`, `status`, `quiet` and `thermal` work. Other Leo work
refuses (75), pointing to `leoctl epoch plan` and `leoctl epoch begin --frozen`. Begin requires the
[freeze](leases.md#6-freeze-and-drain). For the two guards that exclude older builds, see [leases.md, section 4](leases.md#4-the-two-guards).
Never edit or remove them by hand. See [lease-recovery.md](lease-recovery.md) for reboot and SSH outage.

The timed lock stays with every child that inherits it, even after its parent exits. Keep builds, tests and
all their workers under the lock. Start daemons outside it. If a script must start an unrelated daemon,
close every inherited descriptor above 2 and clear the lease and lock markers for that command only:

```sh
env -u LEO_TIMED_LOCK -u LEO_LEASE -u LEO_LEASE_OFFER -u LEO_GPU_LOCK perl -MPOSIX -e 'for (glob "/dev/fd/*") { POSIX::close($1) if m{/(\d+)$} && $1 > 2 } exec { $ARGV[0] } @ARGV or die "$ARGV[0]: $!\n"' CMD...
```

- The timed lock (`<state>/timed.lock`, a flock) excludes timed work from checks. `tools/check.sh` and
  `tools/check-long.sh` take it shared for their whole run through `tools/timed-lock.pl`. The routine and
  vision checks take `check.lock` first (75 if busy, or queue with `LEO_CHECK_WAIT=1`). The vision gate takes
  timed shared separately for each Cargo and listing command, not around the focused runner. Lock order is
  check, timed, GPU. A waiting timed-exclusive acquire blocks new shared holds at `timed.lock.gate`;
  existing holders finish first, within the acquire's `--timeout`. A check that waits for a running timed lease
  keeps the gate shared meanwhile, so it goes before the next timed-exclusive request. `timed-lock.pl` and
  `check-lock.pl` wait by polling, say so at once and again every minute (`still waiting for ...`), and end at
  a signal.
- After a second and then every minute, timed-lock waiters name possible holders (pid, age, command),
  including a child whose starter has ended and a tree that itself waits for a lease. Waiters skip the
  scan during an exclusive run. `leoctl status` shows both kinds of hold. A successful flock leaves a
  flag on the open file even after unlock, so these are clues, not proof. Never kill a process on that basis.
- Do not queue for a lease while holding the timed lock shared: an earlier exclusive ticket can be waiting
  for you. Without a lease, `acquire`, `hold` and `serve` refuse this (exit 1). The long check's bounded
  case is allowed: `acquire --timed none` with `--timeout` at most 60 s.
- The routine check runs formatting and time-sensitive tool tests first, then the other tool tests alongside
  Cargo. Both stay under the timed lock: the tests start concurrent processes. A preparation failure stops
  the other worker. On cancellation the active Python case has up to 45 s for cleanup. If the shell dies,
  a separate watcher stops each background group (see [check performance, §1](check-performance.md#1-what-the-check-does-now)).
  `timed-run lock held` in the summary excludes the check and timed queues. Do not sum overlapping stages.
- A lease takes the machine GPU test lock on each granted host. A test already running finishes first; new
  ones wait. A fill takes the timed lock exclusively and both GPU locks for admission and part claim, not
  for the fill or the segment's residency. Admission waiting counts against `--timeout`.
- Nested checks under a lease verify the inherited timed lock; nested GPU tests verify their GPU lock before
  taking `gpu.lock.run`. The wrapper trusts `LEO_TIMED_LOCK=held` without a lease only for check-within-check
  nesting when there is proven no epoch or witness. `LEO_GPU_LOCK=held` without a lease is not trusted.
  Neither marker lets an acquire skip a lock. A bare `cargo build` is not covered by timed; a bare GPU
  `cargo test` uses the machine GPU lock, not timed.
- `acquire` can make a cooperative server yield (section 6); allow at least its grace plus 30 s. A
  `--no-preempt` service instead makes it wait within `--timeout`. Independent unleased GPU tests wait on
  the GPU lock and cannot ask a service to yield.
- `hold` waits in the lease queue (default `--timeout 0`: exit 75 if blocked). With a resident generation,
  a plain hold exits 1 and names `--replace`; replacement requests release before filling again (section 4).
- Beside resident weights, when throttling is known to be off, the routine check can send part of the model
  tests to host-a. It makes one immediate
  attempt, never queues behind a timed run waiting for this check, and otherwise keeps the tests local. Set
  `LEO_CHECK_REMOTE=0` to disable it, or create `<state>/check-local` on the build host to disable it for **all**
  checks including automatic ones; remove that file to enable it again. The output gives the reason for a local
  run or each host's share, slots, elapsed time and lowest available memory. See [check performance, §1](check-performance.md#1-what-the-check-does-now).
- The [long check](check-performance.md#4-long-check-and-two-host-gpu-stage) distributes whole libtest chunks.
  Both forms of distribution need a committed epoch, matching synced builds and fixtures seeded on host-a
  (`target/debug/leo-check seed-fixtures --host host-a`). No epoch means the same local selection; unknown
  readiness keeps the routine check local but fails the long check. A delivered test failure is never
  rerun.
- Focused GPU tests use `tools/gpu-test.sh -p PACKAGE --lib FILTER` or `-p PACKAGE --test NAME FILTER`
  on the build host, without the routine 5 s ceiling. Under a committed epoch the wrapper's build and the
  runner's preparation each hold timed shared. The runner releases timed **before** queueing: an older exclusive
  ticket could otherwise wait for that hold while blocking the focused ticket. An inherited timed hold without
  a lease is refused. Under a verified lease of this host, Cargo runs here without taking timed again.
  The runner queues once for one host, preferring the peer when both are candidates and free. This leaves the
  build host for routine checks and work that cannot move. Leave `--host NAME` off unless an input is specific
  to one host. `tools/gpu-test.sh --eligibility DIR...` reports workspace preflight without running tests
  ([§8](check-performance.md#8-standalone-focused-gpu-tests)).
- Focused staging includes untracked, non-ignored inputs outside `target/` (16 MiB each, 64 MiB total). The peer
  cache is pruned after focused publication if `<state>/check-stage.lock` on the build host can be taken
  exclusively without waiting. The `gpu-test: host-a cache:` line on stderr summarizes pruning or explains why
  it was skipped. Queued and running work pins its inputs. SIGKILL while queued leaves those pins in place until
  manual `leo-check remote gc`. Run it only when neither host has work preparing, queued or running
  ([cache lifetime](check-performance.md#4-long-check-and-two-host-gpu-stage)).
- An acquire returns the child's status (128 + signal number for signals), 75 on admission timeout, or 124
  on duration expiry (SIGTERM, then SIGKILL after 10 s). `status` probes the other host's prefix-cache stats
  over SSH (2 s connect timeout) and reports unreadable data separately from absence.

### GPU tests' memory

On 2026-12-10 two processes of leo-model's test binary (54 and 50 GB resident) helped exhaust wired memory and panic the
build host (`watchdog timeout: no checkins from watchdogd`), beside two more test processes (16 GB each), the 160 GB
weight hold, a 13 GB VM and the service. The rules since:

- **One independently scheduled GPU test process per host** for `cargo test`, focused runs and the long check.
  A multi-rank test holds the lock and budgets for both children together. The first GPU test
  (`leo_mlx::test::gpu_lock()` or `gpu_lock_for`; `leo_lock::test_gpu` without leo-mlx) takes `<state>/gpu.lock`
  until process exit; a mutex serializes its tests. Under acquire the process takes the nested `<state>/gpu.lock.run`;
  under a lease it must prove the lease holds this GPU lock.
- **Only the routine check can share that hold.** After doctests the CPU group runs independently. On each
  host running GPU tests, `leo-check gpu-lock` takes the
  same exclusive lock, then chooses one to three 32 GB slots above the 24 GB floor from the memory available at that
  moment (three need 185 GB) before staging in `<state>/check-bin/`, GPU warm-up and nextest. The test must prove the
  inherited descriptor holds that exclusive flock on the expected path. A nextest group or environment marker is not
  authority.
- **The routine check beside a resident segment** runs one GPU test at a time on each host. The run and
  each test need 57 GB: a 32 GB slot, or a larger declared peak, above the floor and a 1 GB margin. Short of it they
  give the cached fixtures back to the kernel and read again for at most 1 s (docs/check-performance.md §1). Then the
  GPU group stops with exit 75 and names the segment. Release it with `leoctl request-release` once its users are done
  (`leoctl status`), then rerun the check. The check never waits for the segment, because its timed-run and GPU locks
  may be what the segment's users wait for.
- **A run gives the cached fixtures back at its end.** The tests leave about 21.5 GB of mapped fixture files on the
  kernel's active list, which no count of available memory here includes, neither the server's memory guard nor the
  launch preflight. An admitted focused run, each granted chunk of the long check and the routine check's GPU group
  therefore move them to the inactive list on the host that ran the tests, also after a failure or a memory refusal,
  and before the lease or GPU lock is free. One bounded pass, one line on stderr (`GPU test fixtures: ...`), no effect
  on the result; the files stay cached (docs/check-performance.md §1). Not covered: a run that is killed or whose lease
  expires (there is no watcher), a focused run nested under another lease (its owner is responsible for the fixtures),
  a run without an epoch and plain `cargo test`.
- **The routine check beside `leoctl serve`.** A scoped service holds this host's GPU lock while it serves. The
  check's GPU group waits for it for up to `LEO_GPU_LOCK_TIMEOUT` seconds, then fails with exit 75. Meanwhile the
  check keeps check.lock and the timed-run lock (shared). The service does not yield to a check, only to a queued lease
  (docs/leases.md §13.7). Stop it with `leoctl stop --service` before a check.
- **Slots.** Reserve the peak plus fixture declarations, rounded up in 32 GB slots (minimum one even without a declared
  peak). A test that needs more slots than the run has takes them all and runs alone.
  Set `threads-required` accordingly in `.config/nextest.toml`. Slot flocks last until process exit, even on a kill.
  A shortage of slots fails at once, one of memory within about 1 s;
  `memory short (another process), not a slow test` distinguishes
  the latter from a 5 s timeout. Only plain timeouts with captured output and no failure markers qualify for
  one retry under the same rules. More than ten timeouts, eligible or not, disable retries and fail the check.
  See docs/check-performance.md §1 for reporting and concurrency measurements.
- **The lock wait is visible and bounded.** A process that finds the lock busy prints
  `waiting for GPU tests (<path>): held by pid N <binary>` once on stderr (outside libtest's capture), repeats
  `still waiting ...` every minute, and fails with a message naming the holder after `LEO_GPU_LOCK_TIMEOUT` seconds
  (default 3600). This timeout is for the lock, not for memory.
- **Never wait for memory.** A resident weight segment's users may be queued behind the test's grant or GPU lock.
  Outside the routine check, each test must find `peak + 24 GB` available when it takes its turn (`leo_lock::mem`,
  counted as the launch preflight and the server do, but live). `gpu_lock()` needs the floor alone; `gpu_lock_for(bytes)`
  declares a peak. `leo_mlx::test::require_weights(dir)` and `require_memory(bytes)` check the same floor plus the
  fixture size at load time, even in a child covered by its parent's hold. The two-rank test budgets 23 GB for both
  children (26 GB in the long check), so it needs 47 GB available to start (50 GB long).
  A shortage stops the serial test process at once with exit 75, the available and needed GB and any resident segment.
  Check `leoctl status` before requesting a release. Plain Cargo reports an abnormal exit and the remaining tests
  in that binary do not run.
  `LEO_TEST_MEM_AVAILABLE_BYTES` replaces the measured availability in simulations.
- **Focused placement is not a memory reservation.** The
  [focused runner](check-performance.md#8-standalone-focused-gpu-tests) applies the same 24 GB floor to both hosts.
  It prefers hosts with 23 GB to spare above the floor (47 GB total), or the one with more available memory
  if neither reaches that margin. A test's peak is known only at its turn, and memory can drop while queued. A refusal
  on the granted host means that test is not run; the others continue. No migration or retry. The report gives
  the other host's preflight reading; `--host` can pin a new attempt there.
- **Small footprint.** `gpu_lock_for` sets MLX's buffer cache limit to 2 GB (the server uses 20 GB) and dropping the
  test's guard empties the cache. The batched draft's tests share the draft `dspark::tests` loads (7.5 GB), and the two
  model variants (`plain` and the reference variant `dspark::verify::tests::model`) share one set of loaded tensors.
- A GPU test that takes no lock, or loads a fixture without declaring it, is a bug.

Peaks, measured 2026-12-10 on the build host (partly under the quiet hours' power limit; memory does not depend on
it): each test run alone in its own process (`/usr/bin/time -l <test binary> --exact <test>`), the binary built
before the model variants shared their weights (which changes only the whole runs); `peak` is the
kernel's peak memory footprint in GB (what stays wired or compressed, GPU buffers included),
`RSS` the maximum resident set. A test run in a warm process (after another test loaded the fixtures it shares) adds
only its own part. The whole run of leo-model's unit tests (417 tests, `--test-threads=1`, one process), with the
variants sharing their weights, peaked at 33.0 GB (max RSS 26.1 GB). Declared peaks are the measured ones rounded up.

| Test or fixture | Binary | Peak | RSS | Declared |
|---|---|---:|---:|---|
| reduced model alone (13.4 GB of weights), e.g. `decode::tests::embed_with_engram` | leo-model | 14.3 | 12.5 | fixture: weights + 10 % |
| `load_reduced_model` (the model from its shards, twice the working set while loading) | leo-model tests/load | 17.9 | 28.9 | 18 GB |
| reduced model + test draft (7.5 GB), the DSpark cycle tests | leo-model | 27.8 | 21.9 | fixtures |
| `prefill::ffn::tests::nax_matches_stock_full` (check-long: 384 experts) | leo-model | 12.1 | 8.6 | 13 GB |
| `prefill::attn::tests::core_and_half_match_omlx_bundle` | leo-model | 7.4 | 5.8 | 8 GB |
| `kernels::moe_grouped::tests::grouped_matches_tiles_chosen_routes_384` (check-long) | leo-model | 5.2 | 5.2 | 6 GB |
| `kernels::prefill_attn::attn::tests::attention_matches_omlx_bundle`, `kernels::dspark_draft::tests::head_rows_timing` | leo-model | 4.1, 3.1 | 2.3-4.1 | 5, 4 GB |
| the 128K-cache check-long tests (`batch::tests::batched_attn_matches_loop_long`, `decode_batch_*_long`, `batch::index::tests::batched_index_matches_token_step_long`, `dspark::verify::batch::tests::*_long`) | leo-model | 17-20 | 14-18 | fixtures (the reduced model; the caches are small beside it) |
| the 539,288-key indexer test (`dspark::verify::index::tests::select_rows_past_one_chunk_matches_decode`) | leo-model | 16.1 | 14.0 | fixtures |
| `dspark::tests::sampled_distribution_*` (long: up to 11 min) | leo-model | 27.8 | 21.9 | fixtures |
| the reduced model with the draft, rank tests (`tests/dspark.rs`, `interleave.rs`, `prefix.rs`) | leo-rank | 20.5-24.2 | 14-19 | fixtures |
| the reduced model alone, rank tests (`nll`, `scoring`, `step_model`) | leo-rank | 14.4-15.1 | 12.6 | fixtures |
| `moe_nax` (reference MoE kernels), `synchronize_waits_for_queued_work` | leo-mlx | 1.4, 1.9 | 1.1, 0.4 | none (below 3 GB) |
| `cache_is_not_available_and_trims_at_the_next_allocation` (measured 2026-12-23) | leo-mlx tests/memory | 4.6 | - | 6 GB |
| `kernels::engram_gate::tests::matches_mlx_graph_large{,_all}` (2026-12-23, MLX's peak active memory) | leo-model | 3.5 | - | 5 GB |
| every other GPU test | all | below 3 | below 3 | none (the floor alone) |

The largest fixtures are not shrinkable without re-recording their references (the reduced model is the shape of
the real one with random weights), so the whole unit-test process stays at the sum of the fixtures its tests touch;
with the 160 GB weight hold resident that is the most the host can give a test process and still keep 24 GB
available, which is what the floor now enforces.

A test without a recorded reference can repeat a few layers' weights instead (`Weights::reduced_repeated`,
`draft_repeated`), as the two-rank test does. Its declarations and measured peaks are in docs/check-performance.md,
"Admission".

If a rank cannot load its weights above the floor, the parent stops and reaps both ranks before reporting the
refusal. Rebase an old worktree before running checks beside others.

## 4. Resident weights

`leoctl hold` needs a committed lease epoch. With none it refuses (exit 75), names the commands that begin one and
starts nothing (docs/leases.md section 7).

```sh
leoctl hold [--model-dir D] [--ttl S] [--replace] [--timeout S] # both Macs' segments, until TTL or release
leoctl segment --json [--model-dir D]   # state ("resident", "other", "none" or "unknown"), generation, each host's advertisement
```

- The segment is converted from the pinned HF snapshot (leo.toml `hf_snapshot`, on host-a only): the TP2 target
  weights plus the DSpark draft (the snapshot's `mtp.*`). `serve` (its default, `--decode d5`, and any
  `--decode d<K>`) and bench's DSpark configs load the draft (this rank's split copies, about 8 GB per rank); plain
  runs and `serve --decode plain` use only the target's tensors. A launch attaches in seconds.
- Fill (docs/leases.md section 12): `leoctl hold` is admitted as a lease of both hosts, then holds host-b's
  part in its own process and host-a's in `leo lease-hold`, which it starts there over ssh. host-a converts rank 0
  locally; a sender in its holder converts rank 1 and streams the bytes over plain TCP on en4 (port leo.toml
  `[ports] fill` = 18083, host-a's address only) to host-b's part, which checks a sha256 per tensor. Once both hosts
  advertise the generation it prints `ready resident <bytes> <expires> <manifest sha256> <pid> generation <G>`. Fill
  times: the `ready` event (section 11), and the run dir's `holder-lo.jsonl` (host-b's part) and `holder-hi.jsonl`
  (host-a's part and its sender).
- A launch attaches under `leoctl acquire --shm attach`; without it a launch loads files, and refuses a metadata dir.
- Measured (2026-12-02, two holds of the full model): the local conversion on host-a fills in 19.0–22.9 s
  (7.0–8.4 GB/s), the streamed rank-1 fill on host-b in 22.1–25.4 s (6.3–7.2 GB/s), and the pair is ready in about
  36–38 s.
- If an HF fill would leave less than the memory floor, it tries to evict cached pages of the read-only shards
  named by its manifest. If still short, it checks sibling manifests in the same directory for other shards in
  the same HF Hub cache. The floor is unchanged. The `evict` events report each attempt and its syscall result;
  `ready.sources_evicted_gb` reports the measured change in available memory (-1 if no attempt), and a refusal
  reports the attempt count and available-memory change. Pages of Engram tables hard-linked to these shards can
  be evicted too, so the next launch may read them cold. The network receiver has no local shards to evict.
- **Where things live.** The pinned HF snapshot (`hf_snapshot`) is on host-a only. The metadata dir (`model_dir`,
  e.g. `~/models/flash-1214/`; its basename names the segment) is on both Macs: `config.json`, tokenizer files,
  `LICENSE`, `provenance.json`, and `engram -> ../engram-1214`. The Engram tables (`engram_dir`, e.g.
  `~/models/engram-1214/`) are on both Macs, read from the local SSD at every step and never held. The ranks read
  them through the metadata dir's `engram` link (`<model_dir>/engram/<file>`); leo.toml's `engram_dir` is only
  checked to exist by `leoctl hold`. Each checkpoint revision has its own metadata dir and Engram dir (below,
  "Switching the checkpoint revision"). If the tables are hard links into an HF cache, keep the cache's blobs (the
  same inodes) on the Mac without the snapshot, not its snapshot or repo directory.
- The cooperative `leoctl serve` starts the hold itself when no segment is resident (section 6), with the TTL leo.toml's
  `[hold] serve_ttl_s` (required, no default; read when the service starts, so an edited and synced config applies
  after its restart). `leoctl hold --ttl S` sets its own (the CLI default is 7200 s). When a hold ends under a running
  service (its TTL, `request-release`, a crash; whoever started it), the service starts the next one itself. Its
  front answers 503 while the old segment drains and through a 10 s backoff, the fill (39.7 s at full size,
  2026-12-15) and the launch, so set a long TTL; the whole window has not been measured.
- Run `hold` outside `leoctl acquire` (75 under a lease): it takes its own lease. Releasing the old generation
  ends the ranks of a running cooperative service without a drain (also with `--no-preempt`); the service then
  attaches to the new generation. To let accepted requests finish, preempt the service or stop it first. The service
  can start a second hold just before the new generation is advertised; that one fails harmlessly
  (docs/leases.md section 13.7).
- A release (TTL, `request-release`, `--replace`) withdraws the advertisement first, so nothing attaches to a segment
  that is going away, sends BYE to the attached ranks and waits for them to end. It never kills one and has no
  deadline. `request-release` asks both hosts and returns when no host advertises the generation; the holders exit,
  and the pages come back, after that (about 22 s later at full size, 2026-12-15). `leoctl epoch end` waits for the
  holders. A signal to `leoctl hold` gives the users 30 s, then abandons the segment (docs/leases.md section 12).
- `leoctl hold --model-dir D` (file mode) holds an operator-supplied pre-sliced directory.
- A new revision of the same architecture: "Switching the checkpoint revision" below. `leo-shmd hf-digest`
  (per-tensor sha256 of the converted bytes) compares two builds one Mac at a time.
  A new architecture needs a new layout file (design.md §2).
- Never load a second copy while a segment is resident. A segment that does not serve the launch's model dir is
  refused (rank exit 7, one line naming the fix: `leoctl hold --replace --model-dir D`).
- A launch whose holder dies exits (3); `leoctl status` shows each host's generation and whether its holder answers.
- Manifests are `<data>/shm/manifest-<md>.tsv` on each Mac (host-a also keeps the one it sends from,
  `manifest-<md>.rank1.tsv`). Each generation has its own sockets, in `<state>/admission/segment/1/sock/` on host-b
  and `<state>/lease/segment/sock/` on host-a. `hold`'s exit codes: 0 released on TTL or request; 128+n after
  signal n; 1 a generation is resident (without `--replace`), or it failed; 2 bad arguments; 4 the sync
  records differ or changed since the sync (run `leoctl sync`); 5 missing en4 alias; 75 no epoch, not admitted
  within `--timeout`, or host-a's part not claimed.

### Switching the checkpoint revision

The served checkpoint is DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214` @
`8108c1f477ea07125394e8be834696f6f9b13cfe`); the previous one, kept for rollback, is
DeepSeek-V4.1-Flash-1017 (@ `08c8657f02291e11b6f6b63e0e16014f8e748518`). Compared on 2026-12-15 from the two
snapshots: identical `config.json`, `tokenizer.json`, `tokenizer_config.json`, tensor names, dtypes, shapes and
index total size (so the same layout, `layout_sha256` and prefix-cache directory), but every weight file differs in
value, the two Engram tables (`model-00047/00048-of-00048`) and the DSpark draft (`mtp.*`) included. 1214's
`chat_template.jinja` changed (tool-result blocks, content blocks, an image placeholder); Leo renders prompts with
its own recipe, so nothing changes at run time. 1214 serves images by default (docs/vision-serving.md); the
1017 model directory has no vision and serves text only.

Each revision has its own snapshot (host-a), metadata dir and Engram dir (both Macs) and config file; switching
changes which config is `leo.toml`, never a dir in place. Keep the old revision's snapshot, dirs and config for
rollback. Below, `<host-a alias>` is leo.toml's ssh alias, commands run on host-b (the lock host) unless said, and
`<data>` is `~/.local/share/leo` (each host's `data:` line in `<state>/install.txt` when `XDG_DATA_HOME` is set).

**Prepare a revision** (once; no lock, no GPU):

```sh
# host-a: download, then check every LFS file's sha256 against the Hub's record for the pinned commit
REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214 REV=8108c1f477ea07125394e8be834696f6f9b13cfe
hf download $REPO --revision $REV
SNAP=~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/$REV
curl -fsS "https://huggingface.co/api/models/$REPO/tree/$REV?recursive=true" \
  | jq -r '.[] | select(.lfs) | "\(.lfs.oid)  \(.path)"' > ~/flash-1214.sha256   # 51 files: the 48 shards, 3 images
(cd $SNAP && shasum -a 256 -c ~/flash-1214.sha256)        # every line OK
leo-shmd hf-plan --hf $SNAP --rank 0 --check; leo-shmd hf-plan --hf $SNAP --rank 1 --check
# host-a: the Engram dir (hard links of the snapshot's tables) and the metadata dir with its own engram link
mkdir ~/models/engram-1214 && ln -L $SNAP/model-0004[78]-of-00048.safetensors ~/models/engram-1214/
# (--expect compares with the previous revision's config.json; leave it out when there is none)
leo-shmd hf-meta --hf $SNAP --out ~/models/flash-1214 --expect ~/models/flash-1017/config.json
ln -s ../engram-1214 ~/models/flash-1214/engram
# host-b: copy both dirs (about 203 GB of tables) and check the tables against provenance.json
rsync -a <host-a alias>:models/flash-1214/ ~/models/flash-1214/
rsync -a <host-a alias>:models/engram-1214/ ~/models/engram-1214/
(cd ~/models/flash-1214/engram && for f in model-0004[78]-of-00048.safetensors; do   # two "ok" lines
  [ "$(shasum -a 256 $f | cut -d' ' -f1)" = "$(jq -r --arg f $f '.files[$f]' ../provenance.json)" ] && echo "ok $f"; done)
# the configs (host-b): keep the standing one as its revision's, and copy it with model_dir, hf_snapshot and
# engram_dir changed
cp ~/.config/leo/leo.toml ~/.config/leo/leo-1017.toml       # once, while leo.toml is 1017's
cp ~/.config/leo/leo-1017.toml ~/.config/leo/leo-1214.toml  # then edit; diff the two
```

- `hf-plan --check` reads headers and file lengths (any name, dtype or shape the layout does not match, or a short
  file, fails) and prints the provenance and `layout_sha256`; `hf-meta --expect` takes the previous revision's
  converted `config.json` (its metadata dir's) and refuses any other result (the 1214 one equals 1017's). The
  download check covers the Engram files on host-a too (hard links of the same blobs; `ln` needs the HF cache and
  the Engram dir on the same volume, else copy them).
- `leoctl hold` refuses a metadata dir whose `provenance.json`, on either Mac, names another repo or revision than
  `hf_snapshot` (exit 1, naming `leo-shmd hf-meta`), and a launch refuses a segment whose provenance differs from
  the model dir's (rank exit 7). Nothing checks where the `engram` link points or the tables' bytes at run time: a
  link to another revision's tables would serve mixed weights silently, hence the per-revision Engram dir and the
  sha256 check above.

**Switch** (shown for 1017 to 1214; for a rollback swap the revisions to go
back). The prefix cache is parked by a small script kept on host-b and piped to `sh` on each Mac, with the old and
the new revision as its arguments:

```sh
# once, host-b: ~/.config/leo/park-prefix-cache.sh (OLD NEW: park prefix-cache as .rev-OLD, restore .rev-NEW)
set -e
cd ~/.local/share/leo
test ! -e prefix-cache.rev-$1
if [ -e prefix-cache ]; then mv prefix-cache prefix-cache.rev-$1; fi
if [ -e prefix-cache.rev-$2 ]; then mv prefix-cache.rev-$2 prefix-cache; fi
```

```sh
leoctl stop --service                      # if a cooperative service runs; its ranks flush their prefix cache
cp ~/.config/leo/leo-1214.toml ~/.config/leo/leo.toml
leoctl acquire --timeout 900 --duration 300 -- bash -c 'set -e; leoctl sync
  sh -s 08c8657f 8108c1f4 < ~/.config/leo/park-prefix-cache.sh
  ssh <host-a alias> sh -s 08c8657f 8108c1f4 < ~/.config/leo/park-prefix-cache.sh'
leoctl hold --replace --ttl 43200          # outside acquire; with a segment resident (plain `hold` with none)
leoctl serve                               # the cooperative service, as before
```

- **Config.** Put the revision's config in place as `leo.toml` (a copy, then `leoctl sync`), rather than
  `leoctl --config leo-1214.toml`: a sync records the config path it read (`install.txt`, `file config`) and
  copies the file to the other host's own config path, and every launcher (`run`, `serve`, `hold`) refuses with
  exit 4 a config path other than the recorded one, so with `--config` every later leoctl command, scripts and the
  service included, has to pass the same path. Until the sync, launches refuse the edited `leo.toml` (exit 4) as
  after any edit.
- **Prefix cache.** Its blocks are keyed by layout, `config.json`, build, block size and rank, not by the weights'
  revision, and 1017 and 1214 share the layout and `config.json`: blocks written under one revision would be restored
  under the other without any error. The ranks read only `<data>/prefix-cache/<layout sha>/rank<r>` and
  `leoctl status` only `<data>/prefix-cache/*/rank*/stats.json`, so a sibling `<data>/prefix-cache.rev-<commit>` is
  never read. The script moves `prefix-cache` to `prefix-cache.rev-OLD`, then `prefix-cache.rev-NEW` (written while
  NEW served) back; its `cd ~/.local/share/leo` assumes the default data dir (with `XDG_DATA_HOME` set, use that
  host's `<data>` from `install.txt`). On a host where `prefix-cache.rev-OLD` already exists it moves nothing and
  fails, and the acquire's command stops there. host-b runs first: if host-b fails, nothing is moved; if host-a
  fails, host-b is already switched and only host-a's step remains. Delete the stale copy and run the remaining
  step inside an acquire. It runs inside `acquire` so no rank can run meanwhile. Restored blocks hit only under the
  build that wrote them (section 6, "Prefix cache").
- **Hold.** With a segment resident, `hold --replace` releases it before filling (never two copies); with none
  (e.g. after its TTL), plain `leoctl hold --ttl 43200` (on 2026-12-15 ready in about 40 s). With the service
  stopped first, no service starts a hold of its own in between. Until the new segment is ready,
  launches refuse the old one (another model dir).
- **DSpark** (the default, `d5`) uses the checkpoint's own `mtp.*` draft, which comes with the segment.

**Check the served revision:**

```sh
leoctl segment --json --model-dir ~/models/flash-1214   # "state":"resident": the live generation has this dir's key
M=~/.local/share/leo/shm/manifest-flash-1214.tsv
shasum -a 256 $M             # equals the sha256 in the hold's `ready resident` line: the held segment's manifest
head -1 $M | tr ' ' '\n' | grep -E '^hf_(repo|revision)='   # deepseek-ai/DeepSeek-V4.1-Flash-1214, 8108c1f4…
curl -s localhost:18080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"Hello"}]}'
```

The manifest's header line carries the segment's provenance, which every rank checks at attach against
`<model_dir>/provenance.json` (both name the same commit, or the launch fails), so a successful served request
runs those weights. The hold's run dir names the snapshot it filled from (`command.txt`, `fill:`). On the first switch
to a revision, the first request's `usage.prompt_tokens_details.cached_tokens` is 0. Under the default `d5`, a
temperature-0 reply can differ from `--decode plain` greedy text (docs/dspark.md section 6); to compare with greedy
output, serve with `leoctl serve -- --decode plain`.

## 5. Runs

```sh
leoctl run [--label L] -- bench [--configs plain,d<K>] [--identity] [--regression-prompts] [--identity-config plain|d<K>] [--warmup N --reps N --prompt-tokens N --tokens N]
leoctl run [--label L] -- bench --reps 0 --prompts-jsonl F [--prompts-sets S,..] [--prompts-limit N] [--prompts-tokens N] [--prompts-configs plain,d<K>]
leoctl run [--label L] -- regression [--record]
leoctl run [--label L] -- failtest | hello
leoctl run [--label L] [--rdma-dev A[,B]] -- jaccl-bench [--reps N] [--warmup N] [--with-tp | --engram]
leoctl run [--label L] -- storage-bench [--sizes B,..] [--depths N,..] [--pairs N] [--block-mib N] [--warm-cap-mib N] [--seed N]
```

- `regression`: numerical gate against a known-good Leo build on the served checkpoint (docs/design.md section 5).
  With 1214 resident, the DSpark draft available and matching builds on both Macs, run on the lock host:
  ```sh
  leoctl acquire --hosts all --timed exclusive --shm attach --timeout 1800 --duration 300 -- leoctl run -- regression
  ```
  The command refuses an unpinned checkpoint or mismatched baseline. Check the exit status and each rank's
  `regression.json`: `pass`, `failures`, cross-rank checks and pooled plain and two-row verification statistics.
  The prompts and baseline are compiled in; no separate fixture transfer or checkpoint switch is needed.
  `--record` creates a candidate baseline instead of comparing against the pin (see "Recording a baseline").

- `--rdma-dev` (run only) replaces leo.toml's `rdma_dev` (a device or comma-separated list) for that launch. The
  `MLX_IBV_DEVICES` matrix contains the list in every peer cell. With the default two-device list, JACCL stripes
  collectives of at least 258,560 bytes per rank across en4 and en3; smaller messages use en4 (the first-listed device).
  With one device every size takes the path that smaller messages take with two. TpAllSum takes the same cell: one link per
  device (each its own QP and keep-alive QP), LL messages on the first device, the dense rows of sums of 2 rows or more on
  the second; `--rdma-dev rdma_en4` runs every sum LL on one link.
- `jaccl-bench`: JACCL all_sum (10 KiB ... 20 MiB) and all_gather (258,560 bytes ... 4 MiB per rank) p50/p90 µs and
  GB/s, among them one and two rows of logits (258,560 and 517,120 bytes) and the sums of 26, 40 and 51 prefill rows;
  every result checked bit for bit. Launches of one build differ: on 2026-12-23 the p50 of a 256 KiB gather ranged from
  52 to 111 µs over ten launches each of two builds, so a few launches do not resolve 15 µs between two settings.
  `--with-tp` then starts TpAllSum (prints `TP INIT FAILED`, with the devices,
  when the QPs run out or a link fails its boot probe) and times it against JACCL all_sum on bf16 [R, 5120], R = 1, 2,
  3, 4, 5, 6, 8, 12, 16, 24, 30, 32, each sum evaluated on its own, and `tp_chain`: 82 chained TpAllSums of R rows in
  one evaluation (a verify block's sums; its p50 over 82 is the in-graph cost of one sum). Rank 0's log has the table;
  each rank then prints the transport's stats as one `tp_stats` data line (per link: the proxy post and send-CQE
  latency histograms).
  `--engram` instead times the two-rank exchange at 3.2 / 6.4 / 8.9 MB per rank (at least 30 reps). Each
  sample follows a 40 MiB sum and includes packing, padding, both gathers and reassembly, not table I/O or
  retention. Besides on-time p50/p90, rank 0 reports each exchange time less rank 1's measured sleep
  (`engram_skew_sample`, requested 10 and 100 ms) and percentiles of those differences (`engram_skew`).
- `failtest --case ok|exit|hang|hang1|drop1 [--sums N] [--fail-at N] [--rows R,...] [--gap-ms G] [--late-ms L]` (R 1 ... 32):
  the transport's failure test (crates/leo-rank/src/failtest.rs). `hang` stops rank 1's link-0 proxy, `hang1` its link-1
  proxy (two links and split rows only), `drop1` makes it skip one link-1 post (a lost message: rank 0 must abort with
  ring skew); both ranks must raise in bounded time with no wrong sum
  (`failtest-<case>-rank<r>.json`). `--gap-ms` pauses both ranks before every 50th sum (idle links, proxy naps),
  `--late-ms` rank 0 alone (rank 1 spins that long; above the spin bound, about 1.6 s, both abort).
- `leoctl run -- failtest --case jaccl-sum` or `jaccl-gather`: run each separately with both links, under an
  exclusive two-host lease with a hard duration and a per-launch timeout (allow 120 s per launch). After one
  warm-up of the same collective (517,120 bytes per rank, as a two-row verify's logits: both links), rank 1 stops
  itself with SIGSTOP and rank 0 waits in the next collective. Each writes `failtest-<case>-rank<r>.json` and a log line
  just before that step:
  `phase` = `sigstop` or `waiting`, `pid` local to that host, `unix_ms` in milliseconds since the Unix epoch.
  Expect a timeout on rank 0, a forced stop of rank 1 and a failed launch, not a `done` record.
- Run dir: `<state>/runs/<UTC stamp>-<label>/` with `command.txt`, `install.txt`, `status.json` and
  `rank<r>/{log,init.json,...}` (remote rank dirs are rsynced back at the end).
  Instruments captures of a launch's ranks (`tools/instruments.py record`, docs/profiling.md) go to its
  `instruments/`.
- `bench`: `runs.jsonl` (timed runs), `identity-<name>.json` (`--identity`: 5 prompts, up to 256 tokens),
  `regression-prompts-<name>.json` (`--regression-prompts`: the three inputs from `tests/regression/prompts.json`,
  same schema) and `prompts.jsonl` (workload prompts). `<name>` is `--identity-config`'s: `leo`
  (plain, the default: EOS biased by −100, always 256 tokens) or `leo@d<K>`
  (DSpark as served: no bias, ending at the first EOS, included; both logprob fields unbiased; a DSpark record per
  prompt): the references `served == bench`
  compares a launch against (section 8).
- `<state>/launch.json`: the latest launch; phases `starting`, `running`, `ready`, `stopping` (live), then
  `exited`, `stopped`, `stop_unverified`.
- Launch exit codes: 0; the first failing rank's code; 128+n on signal n; 4 preflight refused (memory, a live
  launch, stray ranks, sync records that differ or changed since the sync, section 2); 5 en4 alias missing; 9 and 10
  `probe spec-policy` stopped itself; 1 other.

### Recording a baseline

Only record for a new checkpoint or an independently accepted numerical change. First diagnose any regression
against the old pin. Do not replace the baseline to clear a failure.

1. Choose a known-good Leo revision and document why. Build it with the recorder and the fixed texts and ids in
   `tests/regression/`. Check the intended snapshot and conversion against the metadata and resident segment
   (section 4). Record the source revision, MLX version and binary SHA-256.
2. With that build synced on both Macs, use the acquire command above with `leoctl run -- regression --record`.
   For temporary builds, sync first inside the grant and restore the standing installation and config in an exit
   trap. Require success on both ranks, then compare `rank0/regression-baseline.json` and
   `rank1/regression-baseline.json` in the run directory with `cmp`. They must be byte-identical.
3. Copy one file unchanged to `tests/regression/` (for 1214, `flash-1214-8108c1f4.json`). For a new revision,
   add it to `BASELINES` in `crates/leo-rank/src/regression.rs`. Compute `shasum -a 256` on the file and update
   `tests/refs.lock`: `regression-baseline <sha256> <repo-relative path>` and a comment with recording date,
   build, MLX version and checkpoint revision. Include the rationale and measurements with the change.
4. Rebuild with the pin, sync under a new grant and run `regression` without `--record` on the build to be tested.

**1214, 2026-12-22.** On two Macs, `leoctl run -- regression` with MLX 0.33.0 against the MLX 0.32.5
baseline took 87.4 s including launch with weights resident. Both ranks agreed on every digest. All 4,364
plain logprobs and the three pairs of prefill and decode cache digests matched the baseline bit for bit.
Depth 1 matched plain greedy on 768/768 tokens. For two-row verification against the baseline's plain scores
(1,536 tokens), mean |Δlogprob| was 1.47e−7, maximum 9.92e−5 and ΔNLL −1.49e−8 nats/token, the same as
verification against plain on the recording build.

After the measurement tools, one subsection per verify, transport or prefill part gives its measured numbers (two Macs,
attached to the resident segment, no throttle, unless said otherwise).

### Measurement tools: `leo-rank probe`, `bench --route-trace`, `tools/route-overlap.py`, `tools/route-sets.py`

Measurement only; serving never calls them. Each `probe` kind runs on both ranks under `leoctl run` (so under `leoctl
acquire`, attached to the resident segment) and writes one JSON line per case to `rank<r>/probe-<kind>.jsonl` in the run
dir (also printed as data lines); the ranks compare the cases' keys at the end. `probe verify`, `verify-batch`,
`stages`, `draft` and `prefill` take `--collective tp,identity`: every case runs with real TP and then with `Identity`
(each rank on its own shard, nothing exchanged: right shapes, bytes and kernels, wrong values after the first layer), so
Tp minus Identity of the same case is the in-step collective cost. `--reps` and `--warmup` set the repetitions. The
flags are in `leo-rank probe <kind> --help`, the fields of each record in the module comment of
`crates/leo-rank/src/probe/<kind>.rs`.

```sh
leoctl acquire --hosts all --shm attach --timeout 1800 --duration 3600 -- bash -c '
  leoctl run --label stream -- probe stream
  leoctl run --label verify -- probe verify --head greedy,sampled --collective tp,identity
  leoctl run --label vbatch -- probe verify-batch --streams 2,4,6 --rows 5 --mix 6,5,5,4,3,2 \
    --head greedy,sampled --attn batched,loop --ctx 512,16384 --collective tp,identity --check
  leoctl run --label stages -- probe stages --collective tp,identity
  leoctl run --label routes -- bench --reps 0 --prompts-jsonl <data>/workloads/workloads.jsonl \
    --prompts-limit 20 --prompts-configs plain,d5 --route-trace'
python3 tools/route-overlap.py <run dir>/rank0/routes.jsonl --per-layer
```

- `probe stream`: achievable bandwidth on each Mac (a sum, a read-reduce and a copy over synthetic buffers), then a read
  of every routed expert's weights of the first `--weight-layers` layers (default 10) through the segment's no-copy
  arrays. That pass needs weights mapped from the resident segment and refuses weights loaded from files;
  `--weight-layers 0` leaves it out. A size that would leave less than 24 GB available on any rank is skipped.
- `probe verify`: one verify block of R = 1..32 rows (`--rows`; the per-row kernels to R = 8) with the kernels
  (`--kernels rows,tiles`) and the head forced. It evaluates what a serving verify cycle evaluates, plus the taps; logit
  biases, the draft and the rollback are not part of it. R = 1 also times the plain decode step. Each block advances the
  cache by R, so the context drifts by about (warmup + reps) × R (`ctx_end`). `out_digest` is the sha256 of the first
  block's outputs: under TP the run fails when the ranks' differ.
- `probe stages`: each stage built alone for all layers with real per-layer weights at real shapes. Stages marked
  `in_greedy_closure` add up to a greedy verify block; compare their sum with `probe verify`. At R = 2 to 5 they time the
  separate kernels, not the verify's folds.
- `probe moe --routes DIR`: the verify MoE's kernel paths (`--path`) timed alone over the 40 layers on replayed routes,
  no collective. Each set first byte-compares the grouped path with the tiles and `grouped-rows` with the rows kernels,
  and fails on a difference. The shared expert's arithmetic differs between the bands, so only the pairs `rows` /
  `grouped-rows` and `tiles` / `grouped` are comparable. Route sets are files `DIR/<name>.bin`: little-endian u16 expert
  ids `[samples, 40 layers, rows, top-k 6]`, the rows from the name (`b<R>`: R rows of independent decode streams;
  `v<S>x<K>`: S sequences of K adjacent verify rows), the samples from the file size. They are built by
  `tools/route-sets.py` and kept under `<data>/routes/<name of the trace>/`, not in the repository. With `--weights
  model` (the default; under `leoctl run`) the route directory must exist on **both** hosts at the same path. `--weights
  synthetic` runs alone on one Mac without `leoctl run` (random weights, the GPU test lock held, the case lines to
  `--out`); a timed run of it still goes under `leoctl acquire`.
- `probe prefill`: where a prefill pass of P rows goes. `--parts` picks the cases: `prefill` (the whole `Model::prefill`
  per `--variants`: `own` as served, `skip` with the MoE half returning zeros and no sum, so `own − skip` is the MoE
  half with its sum, `gate` / `sort` with only the router, or the router and sort, before the zeros, or a forced MoE
  path), `moe` (the MoE alone per `--paths`), `sums`, `engram`, `verify-moe` and `prefix` by default; `memory`, `replay`
  (prefix hits against cold prefills, `--replay-jsonl`) and `batch` (`--batch-mix`, joint passes against solo ones) on
  request. The default prompts route almost like one token and understate the MoE half: use `--prompts-jsonl` for real
  routing. A new binary needs one warm-up pass first (first-use kernel compiles). `--dump-routes DIR` (with `--parts
  prefill`) records the router's expert ids of every (chunk, layer) in an extra untimed pass.
- `prefill_moe_bench` (`leo-model` example, one Mac; takes the GPU test lock, timed runs under `leoctl acquire`): the
  prefill MoE of one chunk split into its steps and whole, on the routes of a `--dump-routes` dump or synthetic Zipf
  routes, and the plan sweep. The module doc has the details; measurements: docs/kernels.md, "Real-route attribution and
  the staged plan".
- `probe draft`: the draft passes of B streams on real text's routes (loads the draft, about 8 GB more per rank).
  `--mode serial` is B draft passes in turn, `batched` one pass for all streams; from B = 2 the merged sums round
  differently, and `vs_serial` records how far. Measured: docs/dspark.md section 2.4. `--mix K_1,K_2,…` (repeatable) names
  the cases by their streams' depths. `--ragged-head rule,rows` (with `--mode batched`) pairs the pass's heads as
  `verify-batch` does; the Markov head keeps its kernel.
- `probe spec-policy --workload FILE --ids A,B,… --cap N[,N…]`: the data to judge a one-stream depth and width policy
  on. Each request (a case of `tools/decode-profile.py workload`, the file at the same path on both hosts) decodes in
  real verify cycles whose width, next depth and confidence read follow a seeded schedule (`--schedule-seed`) instead of
  the policy. Then the draft runs at every position of the text at every depth of `--depths`. A policy can be replayed
  from this: given the text, draft j was accepted with probability min(1, q/p), and a rejected one is a draw from (q −
  p)⁺.
  - Writes `prompts.jsonl`, `cycles.jsonl` (both ranks), `anchors-<id>.json` (both) and `anchors-<id>.bin` (rank 0) into
    the run directory; the module comment has the fields. Fails if the ranks' arrays differ.
  - An unrecorded warm-up runs first. With `--budget-s S` its rates choose the largest `--cap` whose projected time for
    all requests fits; none: exit 10.
  - `--no-anchors`: the live cycles only, for costs. Half of the blocks of depth 2 or more then also get the logits of
    the checkpoint's confidence head (`head`, `head_live`), computed as a serving draft would, to price it.
  - Every eighth cycle's block is drafted again alone and must have the live confidences bit for bit; a difference on
    the first request ends the run with exit 9, its files written.
  - Compare cycle times within one run only ([Decode operator profile](#decode-operator-profile)), and leave out the
    cycles with `prepared` false: on short prompts they include first-use compilation.
  - Loads the draft like `probe draft`, and refuses a request that could leave less than 24 GB available. 12 requests of
    640 tokens took 188 s with load and warm-up (two Macs, 2026-12-24).
- `tools/spec-policy-replay.py`: chooses the one-stream speculation rule from those recordings (docs/dspark.md section
  5, "Drafting by survival"). It needs numpy, scipy and numba, which the check's `python3` lacks; no GPU, no lease.

  ```sh
  PY="uv run --no-project --python 3.12 --with numpy==2.5.5 --with scipy==1.18.1 --with numba==0.68.1 python"
  $PY tools/spec-policy-replay.py --self-test
  $PY tools/spec-policy-replay.py price HEAD_RUN --train RUN --out price.json          # HEAD_RUN: recorded with --no-anchors
  $PY tools/spec-policy-replay.py train RUN --price price.json --out frozen.json        # 12 prompts of 640 tokens: 25 s on one core
  $PY tools/spec-policy-replay.py score --train RUN --sealed RUN2 RUN3 --frozen frozen.json   # once, on prompts no choice has seen
  ```

  `train` prints the best setting of each kind of policy and freezes the choice; `score` prints the table and "adopt",
  "stop" or "inconclusive".
- `probe verify-kernels --out FILE`: the attention and index kernels of a ragged verify cycle timed alone on one Mac
  (random inputs at the per-rank shapes; no `leoctl run`, no TP, the GPU test lock held, 24 GB checked free). A case is
  N rows of several streams, all at `--ctx` tokens: `--rows N` makes streams of 5 rows, `--mix` takes `SxR` or `a-b-c`.
  `--attn bq,mq` and `--index native,ragged` name the kernel arms.
- `probe batch --prompts-jsonl FILE`: batched plain decode steps on independently prefilled workload prompts, with
  one-step lazy lookahead; an unforced B = 1 baseline is always included. `--proj`, `--moe` and `--attn
  auto|loop|batched` (the per-sequence loop or the batched core serving runs; both give the same bits) force measurement
  kernels. Mismatched rank digests fail the run. Prefill and decode are guarded against `--min-headroom-gib` (default
  24) by estimates, which are no substitute for monitoring memory.
- `probe verify-batch`: the batched DSpark cycle minus the draft: B streams, each on its own cache with its own block of
  R_i rows, in one ragged batched verify (docs/dspark.md section 12), the one host read and the rollbacks. The batches
  are `--streams B` × `--rows R` and every `--mix R_1,R_2,…` (B ≤ 8, Σ R_i ≤ 32; with `--chained` up to two consecutive
  blocks, B ≤ 16, Σ R_i ≤ 64; `--part all`, `--attn batched` only). `--attn loop` runs the same streams one after the
  other, the time-sliced cost the batch replaces. `--part` times one part alone. `--check` compares each stream with its
  own single-stream verify. `--ragged-attn rule,bq,mq` × `--ragged-index rule,native,ragged` run every case on each pair
  of ragged kernels in one build (`rule` is the serving choice), byte-compared with `--check`. `--ragged-proj rule,tiles`
  runs every rep of a whole cycle with the dense projections on the serving rule and on the wide tiles, in alternating
  order on the same caches; the `… proj-tiles` record has each rep's difference (`paired`: tiles minus rule, wall and
  eval, with the mean and its 95 % half width). `engram-rows` is the rule with Engram's projection alone on `each_row`,
  `query-rows` with the index queries alone on it; `--ragged-proj engram-rows,rule,engram-rows` adds a second first arm,
  whose difference is the noise. `--ragged-head rule,rows` pairs cycles the same way on the serving rule's head and on
  `leo_head_rows` (`… head-rows`); `head_on_tensor_unit` says, per block, which of the two a record ran. Several values
  of either option are refused in a launch that did not qualify for the tensor unit. Vary one of the two at a time.
- `bench --nll-jsonl FILE --reps 0` with one of the following pairs two paths on the same texts and reports ΔNLL with a
  paired bootstrap interval per set (gate ±0.005 nats/token); logprob bits must match across ranks:
  - `--nll-batch B`: groups of B independent texts in batched decode against each alone in plain decode (a text without
    a `continuation` gets one from plain greedy decode first);
  - `--nll-batch B --nll-verify-rows R_1,R_2,…`: the same through ragged batched verify blocks, against each text alone
    through single-stream blocks of the same rows (ΔNLL = batched − alone; no draft is loaded);
  - `--nll-prefill-path native`: a forced prefill MoE path against the normal one, both scoring both greedy texts;
    `--nll-prefill-max-rows` defaults to 170: larger prefills run the normal path twice as byte-equal repeatability
    controls, excluded from the estimate. Input lines omit `continuation`;
  - `--nll-prefill-batch K [--nll-prefill-batch-cut R_1,…]`: groups of K texts in one batched prefill against their solo
    prefills.
- `bench --route-trace` (with `--prompts-jsonl`): each workload generation's routed experts, one line per generation in
  `rank<r>/routes.jsonl` (`ids_b64`: little-endian u16 `[rows, n_layers, topk]`). The ranks' routes must agree. The
  trace only keeps arrays the step already computes; outputs are bit-identical with it on or off.
- `tools/route-sets.py FILE[:TAG]... --out DIR`: writes `probe moe` route sets from the recorded routes, and exits 1
  when the one-sequence sets differ from the verify-traffic measurement of docs/dspark.md section 13 by more than
  `--tolerance` (15 % by default): the traces are not representative.
- `tools/route-overlap.py FILE[:TAG]...`: distinct experts per layer for B independent sequences, for R adjacent rows of
  one sequence and for batched DSpark; expert popularity; routed bytes per step for expert-grouped against per-row MoE.

#### Verify blocks to 32 rows (2026-12-05)

`probe verify --kernels tiles`, TP, greedy (sampled within ±0.4 ms; pipelined 0.1–2.9 ms lower), 20 reps, wall p50 ms
per block; rank 0, rank 1 within 0.05 ms:

| R | 1 | 2 | 4 | 6 | 8 | 9 | 10 | 12 | 16 | 17 | 20 | 24 | 28 | 30 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx 512 | 14.65 | 18.01 | 23.17 | 28.32 | 31.92 | 40.07 | 42.36 | 47.09 | 56.00 | 62.60 | 69.33 | 79.30 | 91.70 | 96.74 | 101.16 |
| ctx 16384 | 14.80 | 18.19 | 23.22 | 27.99 | 30.59 | 38.51 | 41.05 | 45.51 | 53.13 | 59.34 | 66.38 | 74.28 | 85.71 | 90.19 | 94.15 |

- These times precede the two changes below. The work-item grouped MoE took 1.4 ms off at 9 rows, 5.5 at 16, 10.2 at 24,
  13.3 at 30 and 14.9 at 32 (ctx 512); a 30-row block's 82 sums took 8.5–8.6 ms on that build and 3.31–3.58 ms with the
  two-link sums.
- 8 → 9 rows adds 8.2 ms: the projections, `each_row` and the sums go from one call to two. 16 → 17 adds 6.6 ms (two
  calls to three; the head and the MoE's shared expert from one to two); the projections' own share is about 1.5 ms
  (docs/kernels.md). Host graph build: 13.5 ms CPU at 32 rows (ctx 16384), always below the GPU time.
- `out_digest` was equal on both ranks at every R = 9..32, both heads, both contexts.

`probe stages` on the same build (TP, ctx 2048, random activations, which route to more distinct experts than real text;
wall p50 ms):

| stage | R = 8 | 16 | 24 | 32 |
|---|---|---|---|---|
| attention projections (tiles) | 4.77 | 8.65 | 12.32 | 14.24 |
| attention core, block mode | 2.34 | 3.62 | 4.99 | 6.34 |
| compressor / indexer | 1.90 | 2.88 | 3.90 | 4.76 |
| FFN mix | 1.41 | 1.53 | 1.34 | 1.54 |
| MoE (tiles below 10 rows, grouped from 10) | 20.26 | 36.35 | 49.76 | 63.75 |
| head greedy / sampled | 1.43 / 1.54 | 2.08 / 2.37 | 2.98 / 3.45 | 3.68 / 4.10 |
| Engram | 1.05 | 1.64 | 2.26 | 2.86 |
| greedy closure sum | 32.2 | 55.8 | 74.5 | 97.2 |

#### TpAllSum on two links (2026-12-05)

Sums of `TPC_DENSE_MIN` = 2 rows or more send 2/5 of their rows LL on en4 and the rest dense on en3; a sum of up to 32
messages is one dispatch (docs/kernels.md, "TpAllSum on two links"). `jaccl-bench --with-tp --reps 30`, `tp_chain` (82
chained sums of R bf16 rows of 5120, a verify block's count), p50 µs per sum, rank 0 (rank 1 within 0.5 µs per sum):

| R | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 24 | 30 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one link (4 runs of the build before) | 13.1–16.3 | 15.0–16.6 | 17.1–17.8 | 19.3–19.6 | 23.6–23.9 | 28.1–28.5 | 36.9–37.2 | 45.8–46.2 | 63.7–64.2 | 77.1–77.4 | 81.4–82.0 |
| 2/5 on en4 (3 runs) | 12.9–16.4 | 13.0–15.9 | 14.4–16.9 | 15.2–17.0 | 17.9–19.2 | 19.8–20.9 | 23.2–23.6 | 26.5–29.2 | 34.7–36.5 | 40.4–43.6 | 42.3–45.5 |

- **Per 30-row block** (82 sums): 3.31–3.58 ms, against 6.33–6.35 on one link. Other splits: 1/3 of the rows on en4
  3.94–3.96, 1/4 3.64. This build with `--rdma-dev rdma_en4` equals one link.
- On one link a dispatch costs about 10.7 µs plus 2.24 µs per row (8 ≤ R ≤ 32): 20 KiB of wire lines per 10 KiB row, 9.1
  GB/s. Splitting a sum into dispatches of at most 8 messages cost about 8.8 µs per extra dispatch, 2.2 ms per 30-row
  block.
- `probe verify` (tiles, ctx 512, TP greedy, wall p50 ms, one link / two links): R = 2 17.92–18.14 / 17.81–17.84, 16
  54.87–55.19 / 53.37–54.08, 30 93.15–94.82 / 90.64–92.78, 32 97.78–99.86 / 95.53–97.97.
- Proxy (stats line): post p50 0.3–0.8 µs, p99 ≤ 1.1 µs on both links; send-CQE p50 6–8 µs on en4 (LL), 4.1–4.7 µs on
  en3 (dense).
- `failtest`: ok (2000 sums, R = 1, 2, 3, 8, 30, 32, with and without 300 ms pauses every 50 sums, two links and one) 0
  wrong in 6 runs; hang and hang1 end both ranks 1.7–2.2 s after the failure, exit 0.36–0.39 s, 0 wrong. `drop1` aborts
  both ranks at once ("ring skew ... on link 1", 0 wrong): each dense message carries one 8-byte {seq, seq} trailer,
  without which a lost message would shift every later row unseen.
- **Spin bound.** `failtest --late-ms L` holds rank 0 back L ms every 50 sums. L = 1000 passes (rank 1's longest spin:
  3.7e6 polls, so the 6e6-poll bound is about 1.6 s); L = 3000 aborts both ranks ("no recv CQE"). With a 30e6 bound (a
  measurement build) L = 8000 ended at the host's 5 s proxy watchdog: the GPU spun 5 s without any Metal-side limit.

#### Expert-grouped MoE work items (2026-12-05)

`probe moe --weights model` on the 2026-12-03 route sets, ms per 40 layers (GB/s on distinct routed bytes), 10 reps;
rank 0, rank 1 within 1 %. `GROUPED_ROWS` was 9 then; docs/kernels.md, "Expert-grouped MoE", has the kernels and later
changes:

| set | rows | distinct experts | `_mma` tiles | rows kernels | grouped |
|---|---|---|---|---|---|
| v3x3 | 9 | 35.1 | 21.2 | 23.8 | 17.9 (742) |
| b9 | 9 | 40.4 | 22.1 | 24.9 | 19.4 (786) |
| v2x5 | 10 | 35.1 | 22.3 | 23.1 | 18.4 (720) |
| v4x4 | 16 | 53.3 | 31.2 | 35.4 | 26.1 (772) |
| b16 | 16 | 51.4 | 32.1 | 36.0 | 27.0 (720) |
| v4x5 | 20 | 59.3 | — | 43.7 | 30.1 (743) |
| v6x4 | 24 | 67.8 | — | 52.8 | 35.0 (732) |
| v6x5 | 30 | 78.0 | — | 66.3 | 41.2 (715) |
| b30 | 30 | 73.6 | — | 67.5 | 40.7 (683) |
| v8x4 | 32 | 82.6 | — | 66.8 | 43.3 (720) |
| b32 | 32 | 86.5 | — | 67.8 | 44.7 (730) |

The grouped kernel before it took 51.0 / 51.1 ms on v6x5; the work items are 12–22 % faster on every set from 9 rows.
The probe's byte-compare against the tiles passed on every set on both ranks.

#### Ragged batched verify (2026-12-05)

`probe verify-batch`: the DSpark cycle minus the draft (the batched verify, the host read of every stream's packet and
the rollbacks), greedy, TP, 20 reps, wall p50 ms; rank 0, rank 1 within 0.1 ms. Blocks of 10 or more rows still ran the
grouped MoE before the work items; the grid of the newer build is in section 8, "The join against the row cap alone, and
the refit". `loop` runs the same streams' single-stream verifies one after the other:

| streams | ctx 2048 loop | batched | ctx 16384 loop | batched |
|---|---|---|---|---|
| 2 × 5 | 50.5 | 37.5 | 51.6 | 38.4 |
| 4 × 5 | 100.9 | 63.5 | 103.1 | 65.1 |
| 6 × 5 | 151.4 | 88.8 | 154.5 | 91.8 |
| 6, 5, 5, 4, 3, 2 | 142.4 | 78.1 | 144.8 | 80.8 |

The cost follows N, the call's total rows, as a single sequence's block does. TP − Identity at 6 × 5: 9.1 ms (ctx 2048)
and 9.0 ms (16384). The parts (`--part`; the attention core over the 40 layers on projections of random tokens; `index`
is the window blocks plus the compressors and indexers, without the ragged attention):

| streams | ctx | trunk | head | core | window | attn | index |
|---|---|---|---|---|---|---|---|
| 2 × 5 | 2048 | 37.0 | 0.63 | 4.6 | 0.45 | 2.6 | 1.9 |
| 4 × 5 | 2048 | 62.7 | 0.87 | 7.5 | 0.79 | 4.5 | 3.5 |
| 6 × 5 | 2048 | 87.5 | 1.21 | 11.1 | 1.16 | 6.2 | 5.2 |
| 6 × 5 | 16384 | 90.4 | 1.22 | 14.4 | 1.15 | 6.3 | 6.1 |
| 6, 5, 5, 4, 3, 2 | 2048 | 76.8 | 1.15 | 10.2 | 1.17 | 5.4 | 5.2 |
| 6, 5, 5, 4, 3, 2 | 16384 | 79.5 | 1.14 | 13.1 | 1.15 | 5.4 | 5.7 |

- **Each stream against its own verify** (`--check`): at 2 × 5 (N = 10, the band of its own 5-row block) every stream
  bit for bit. From N = 17 a stream runs on the 17–32-row band and its own block on the tiles: rounding only
  (docs/kernels.md). The targets agree on 80–100 % of the rows; over those rows |Δlp| is at most 0.22 (ctx 2048) and
  0.45–0.53 (16384) greedy, and at most 0.78–2.48 sampled.
- **Paired NLL** (`bench --nll-batch 6 --nll-verify-rows 6,5,5,4,3,2`: 24 texts, 2283 tokens, batched against each text
  alone): ΔNLL +0.0015 nats/token (95 % CI +0.00003 … +0.0029); code −0.00007 (−0.0016 … +0.0016), GSM8K +0.0025
  (+0.0004 … +0.0047), inside the ±0.005 gate; logprob bits equal on both ranks.

#### Prefill attribution (2026-12-06)

Where a short prefill's time goes (`probe prefill`, 5 timed reps after 2 warm-ups, p50 wall ms; rank 1, rank 0 within
1.0 ms). Real prompts (HumanEval, MBPP and GSM8K concatenated, cut at P), TP, context 0; the MoE half is `own − skip`;
bytes per layer are this rank's shared expert (18.2 MB) plus 9.40 MB per distinct routed expert, over 40 MoE layers.
Chunks under 171 rows ran the native block kernels then; from 32 rows they now run NAX ("Short-prefill NAX" below):

| P | MoE path (then) | experts touched / layer | whole pass | rest (`skip`) | MoE half | MoE half GB/s |
|---|---|---|---|---|---|---|
| 32 | native blocks | 66 (17 %) | 129.0 | 31.8 | 97.3 | 263 |
| 72 | native blocks | 106 (28 %) | 191.1 | 41.6 | 149.5 | 271 |
| 128 | native blocks | 133 (35 %) | 241.6 | 48.5 | 193.2 | 263 |
| 170 | native blocks | 145 (38 %) | 272.6 | 54.1 | 218.6 | 253 |
| 171 | NAX | 146 (38 %) | 167.9 | 53.9 | 114.1 | 488 |
| 256 | NAX | 169 (44 %) | 204.7 | 66.1 | 138.5 | 464 |
| 532 | NAX | 215 (56 %) | 311.7 | 113.7 | 198.0 | 412 |
| 1024 | NAX | 246 (64 %) | 457.1 | 178.1 | 279.0 | 334 |

- **The MoE half is the stream of the experts the prompt touches**, not a fixed cost: it grows sub-linearly with P. The
  rest (attention halves, Engram, hc, sums, embedding) is about 28 ms + 0.17 ms per token. A served prefill tick adds
  the engine's per-slice work (about 10–35 ms, not attributed here). At context 2048 every row is within +1 to +6 ms.
- Not the cost (TP, repeated-unit prompts, context 0, P = 72 / 170 / 532 / 4096): the 80 JACCL sums alone 8.3 / 15.0 /
  35.4 / 248.9 ms; TP − Identity +7.7 / +19.4 / +44 / +257 ms; the two Engram layers 1.4 / 1.7 / 2.9 / 16.4 ms. The GPU
  is busy 95 % of the pass's wall time. One 4096-token prefix block: restore 0.17 ms, key chain 0.01 ms.

The MoE paths alone (random unit-variance inputs through the real gate, near-uniform routes; 40 layers, TP, p50 ms, GB/s
on the bytes read):

| P | experts | grouped | unsorted | native blocks | NAX |
|---|---|---|---|---|---|
| 32 | 131 | 77.0 (602) | 81.0 (572) | 157.0 (296) | 82.5 (563) |
| 72 | 212 | – | 174.0 (430) | 248.5 (300) | 129.3 (578) |
| 128 | 261 | – | 293.0 (313) | 302.2 (304) | 157.1 (585) |
| 170 | 283 | – | 382.8 (260) | 328.4 (303) | 172.2 (579) |
| 256 | 308 | – | 564.7 (193) | 366.2 (296) | 192.8 (563) |
| 532 | 337 | – | – | 469.7 (252) | 230.7 (513) |
| 1024 | 353 | – | – | 674.9 (184) | 286.7 (433) |
| 4096 | 367 | – | – | 2030 (63) | 613.8 (210) |

The verify's `moe_grouped` on the same inputs (no sum) took 55.8 ms at 32 rows, 95.5 at 64, 165.1 at 128 and 291.1 at
256: the fastest below about 100 rows, behind NAX from about 128. The batched prefill (docs/design.md section 4) and the
reason no prefill + verify pass was built rest on this section.

#### Engram row reads ahead of the layer (2026-12-12)

A prefill chunk reads each Engram layer's table rows when it builds the attention half four layers before that layer, or
its first half for layer 1 (`prefill::pipeline::ENGRAM_READ_AHEAD`). Since 2026-12-23 a split read of layer 1 starts on
layer 1's own attention half instead: its row op and gathers share one CPU stream with the rank sums, and on the first
half they ran ahead of layer 0's, so the GPU waited for the table's pages before the first sum. The rows are still staged
before the first half. Read at the Engram layer itself, the rows left the
GPU idle from the start of each `engram_rows` interval to its end: on one Mac (reduced model, 1024 rows) 9.0–9.5 ms at
layer 14, none with the read-ahead, and 10.2–12.3 ms at layer 1, 4.3–5.6 with it (layer 1's read takes longer than layer
0 on the GPU, about 0.4 µs per row id). Only the order of host dispatch changes; the outputs are byte-identical.

Two Macs, 2026-12-13: `probe prefill --parts prefill --ctx 0` on the workload prompts concatenated, 3 timed passes after
1 warm-up, rank 1 (rank 0 within 0.1 ms), wall ms p50; experts: distinct per layer and MoE call:

| rows | experts | own before | own with it | change | skip before | skip with it |
|---|---|---|---|---|---|---|
| 512 | 213 | 288.8 | 289.2 | +0.4 | 100.0 | 99.2 |
| 2048 | 270 | 773.3 | 765.3 | −8.0 | 334.2 | 324.8 |
| 8192 | 280 | 2337.0 | 2298.4 | −38.6 | 1066.1 | 1026.2 |
| 32768 | 272 | 9491.0 | 9276.9 | −214.1 (−2.3 %) | 4444.7 | 4338.4 |

No served difference was resolved in thinking mode at 1, 4 and 6 streams (two sessions per arm; the sessions of one arm
differed by up to 17 % in per-stream tok/s).

**The sums in a 512-row pass** (traced, both ranks): each of the 80 `all_sum` calls (two per layer, [1, 512, 5120] bf16)
takes 0.35–0.37 ms on MLX's CPU communication stream, almost all of it wire time (about 15 GB/s). The exposed cost of
all 80 lies between 0.1 and about 30 ms per pass (the GPU idle of 0.1 ms is a lower bound: a command buffer that only
waits counts as busy).

#### Engram rows staged ahead of the layer (2026-12-17)

The read-ahead keeps the rows it reads: when it submits a read (`READS_AHEAD` = 3 ahead), the `EngramStager` (one per
prefill Engram) reads the chunk's distinct rows into a staging buffer, and the layer's row op copies them from there, or
from the mmap where a read is missing, unfinished or failed. The bytes are the same either way. The module comment of
`crates/leo-mlx-sys/cpp/tp/engram_stage.h` has the rules and bounds: at most 2 · `READS_AHEAD` jobs alive, 27.6 MB each
(a 4,224-row chunk), 166 MB in all. The model fails to load if the stager's thread cannot start. Decode, verify and
batched-prefill reads do not use it.

Since 2026-12-25:
- **The reader** is one thread that takes the jobs in order. It lays a job out (sorts its row ids, allocates the staging),
  then copies the rows from the table's mapping in chunks of 128, and advises the pages of the next 8 chunks ahead of the
  copy, both tensors, each page once.
- **The advice depends on what is missing.** One thread's `madvise` sleeps in the kernel for a missing page;
  `fcntl(F_RDADVISE)` starts the read and returns. On resident pages `madvise` is the cheaper call. So the reader first
  looks at 256 of a job's pages with `mincore` (0.2 ms) and takes F_RDADVISE from an eighth missing on.
- **The row op of a split read copies chunks beside the reader** instead of sleeping. It waits only for the job's layout,
  at most 350 ms from its start on the CPU stream, then claims chunks until none is left. It never waits for the chunk the
  reader has in hand: that one, and whatever a failed, dropped or late job lacks, it advises and reads from the mmap. So a
  stalled reader costs it 350 ms, or one chunk. A read without a job advises all its rows at once. A read on one host never
  waits and copies no chunk: it advises its rows while its job is unfinished.

Before 2026-12-23 a planner and 16 `pread` threads read the jobs. Until 2026-12-25 the one reader advised a whole job with
`madvise` before its first copy, and the op slept until the job ended.

Timeline rows: `engram_read` (a job from staging to the reader's last read), `engram_rows_wait` (a split read's op waiting
for the layout, and how the wait ended), `engram_rows_copy` (the chunks it copied, then its rows from the staging),
`engram_rows_staged` (the same, with the rows it lacked) and `engram_rows_fallback` (the copy of those from the mmap).
`EngramStager::counters` counts the waits' time, deadlines, incomplete jobs and the rows copied, advised and read from the
mmap.

**Measured** 2026-12-24, two Macs, cold prompts of 8,192 tokens. Before each run a text's own pages are set on both Macs, an
even selection. Normal use: 83 % and 69 % of them in memory on host-a and host-b (the medians of never-sent prompts). Very
cold, as after a restart: 28 % and 17 %.

*The readers alone*, without GPU, on the real tables, the row ops started as in served traces: the first one 47 ms after
its staging, with all pages in memory 30 ms. Sum of the four row ops' durations on the slower Mac, ms, median [range];
others used at most 8 cores:

| Pages | Runs | 16 `pread` threads | One reader, `madvise` first | This reader |
|---|---:|---:|---:|---:|
| normal use | 12 | – | 136 [96–285] | 63 [46–74] |
| very cold | 6 | 487 [398–853] | 1,162 [1,019–1,344] | 222 [190–444] |
| all in memory, mapped | 6 | – | 8 [4–13] | 9 [4–15] |
| all in memory, not mapped | 6 | – | 44 [39–79] | 27 [23–44] |

*Served*, resident 1214, unthrottled, thinking high, T 1.0, top_p 0.95, SSD tier off, one request at a time, all readers in
one server and chosen per request, the same texts for each. `prefill_ms` of the slower rank, median (all pages in memory:
mean of two runs per text and reader); differences within texts, mean ± 95 %. A text sent alone gave the same tokens and
logprobs with every reader:

| Request | Texts | One reader, `madvise` first | This reader | Difference |
|---|---:|---:|---:|---:|
| normal use | 10 | 2,195 | 2,101 | −95 ± 42 |
| very cold | 5 | 3,144 | 2,260 | −871 ± 151 |
| all pages in memory | 4 | 2,016 | 2,016 | +0.5 ± 2.0 |
| 512 rows, all pages in memory | 8 | 267 | 268 | −0.1 ± 0.7 |

- **At normal use the reader that ran second on a text was about 50 ms faster,** whichever it was. The order was balanced:
  −45 ms on the five texts where this reader ran first, −146 on the others.
- **Against the 16 threads** in today's schedule, very cold: 2,498 ms, so −270 ± 96 ms with this reader.
- **Decode beside a cold 16,384-token prompt** (one and eight streams, two pairs of runs each, too few to size a small
  effect), reader before and this one: the decode cycles between the prompt's slices took 26.3 and 25.0 ms, with eight
  streams 100.5 and 99.3 ms. The time from the prompt's arrival to the end of its prefill was shorter in all four pairs,
  by 4 to 165 ms.
- Not measured: memory pressure, reads on one host, prompts with images.
- A 16K slice needs about 0.13 GB of rows but reads 4.4–4.5 GB: nearly every row is its own 16 KiB page.
- Staging itself was adopted on 2026-12-17 with the reader of that time: served prefill −8.1 % and −8.8 % at 16,630 and
  32,930 tokens, +2.9 % at 4,630.

#### Engram reads carried into the next slice (2026-12-17)

Each prefill slice is one `pipeline::run`, and its first row ops used to start unstaged. A slice now stages the next
slice's first reads (chunk 0 table 0, chunk 1 table 0, chunk 0 table 1) in its own tail: the engine names the context
after it (`StepModel::set_prefill_next`), the run's end keeps the carried jobs reading, and the next run takes one only
where its first reads match exactly (table, position, ids) and discards the others. A cancel between slices, a failed
run and every idle tick drop them (`StepModel::drop_prefill_carry`). They count among the staging bounds above, and only
change where a row's bytes are copied from. The timeline row `engram_rows_queue` spans a row op's enqueue to its start
on the CPU stream (aux 1 when it carries a staged job).

The shipped code against main: served thinking-mode requests, `max_tokens` 16, SSD tier off, natural text from one
repository, unthrottled, 4 timed sets per arm, 8 sessions (4 warm with different prompts per arm, 4 cold with the same);
median `prefill_ms` (rank 0) of 32 requests per arm:

| prompt tokens | without | carried | change |
|---:|---:|---:|---|
| 4,630 (one slice) | 2026 | 2036 | +0.5 %: no effect |
| 16,630 (a full slice and 245 rows) | 5599 | 5548 | −0.9 %: no effect |
| 32,930 (two full slices and a short third) | 11053 | 10409 | −5.8 %: faster in all 8 sessions, beyond the rule in 5 |

- The four cold sessions may have been partly warm on host-a: its eviction step failed (corrected 2026-12-19), so their
  figures may be biased either way by arm order. Two sessions were noisy or drew prompts with few distinct rows.
- Two prompts of 32,930 and 16,630 tokens at once (4,096-token slices; one traced session of three pairs, indicative
  only): the later request's time to first token was 18.4 / 18.5 / 17.7 s against 20.7 / 20.5 / 20.6 s.
- The row op on a CPU stream of its own, apart from JACCL's sums, was measured and rejected: pooled +1.0 / −1.2 / −0.1 %
  at 4,630 / 16,630 / 32,930 (16 requests each), a win in no session, 4–6 % more rank CPU.
- QET parts A–C passed with the ranks bit-identical.

#### Engram pages read for the next requests in line (2026-12-24)

This helps requests that wait behind other work. One with a prefix hit on an idle server gets a head start of a few
milliseconds, its restore (not measured); a cold prompt on an idle server gets none. When the first Engram reads of a slice
start:

- **A request on an idle server:** when its slice starts, a few milliseconds after the engine knows its tokens. One with
  a planned prefix hit starts on its restore tick, as a request in line.
- **A slice after another one of the same request:** in the tail of that slice (the section above).
- **A request that waits,** behind another prefill, running streams or for a free place: once it is one of the next two
  in line. Rank 0 names those two in every tick (`Tick::ahead`), and the first time also sends the tokens of its first
  two chunks after the planned hit, with the replayed rows and their history before them. A tick names at most one new
  request; a second one follows in the next tick.

Each rank hashes the named tokens on a thread of its own and hands the stager the rows it reads itself
(`StepModel::read_ahead`, `EngramStager::ahead`). The stager's one reader brings their pages into the file cache: layer
1's for the first chunk, then the second, then layer 14's. Nothing is staged or copied, and the request's own slice
stages, advises and copies as it does without this, so no output depends on it.

Limits:
- **Two requests, text only.** One that starts, is cancelled or is overtaken drops off the line, and its reads stop with
  the next tick. When no tick follows (nothing runs), they go on to their end.
- **256 pages in flight,** and only while no staged job waits: a running prefill's read waits for one such batch at most.
- **File cache:** about 2.9 GB per cold 8,192-token request and rank (about 180,000 pages of 16 KiB, counted from the row
  ids of 24 prompts; the largest hint advised 272,000, 4.5 GB). The slice would read the same pages; they are read earlier,
  not more. A plan that the ranks' vote shrinks costs its reads.
- **Memory guard:** pages read through the mapping count as active, also those that were in memory but inactive, so what
  the guard sees as available falls by nearly the size of the hint: by 2.6 and 2.7 GB on the two ranks for a hint of 3.1 GB
  beside one decoding stream, against 0.1 to 0.2 GB without one (2026-12-24, one trial). The largest hint seen, twice, makes
  9 GB per rank the worst case for two requests. The request's own slice takes most of it anyway. For a named request that
  never starts, the memory stays counted as used until the pages go to the kernel's inactive list. A request at the head
  of the queue that waits for an idle memory sample is priced on a sample its own hint has already lowered: at the margin
  it can wait or be refused where it would have been admitted without the hint. The ranks usually move these pages back
  before that sample ("Warm Engram tables", section 8), but not while less than 4 GB is uncounted, more than a hint of
  usual size. The two have not been run together.
- **A request that arrives during the last slice before its own** gets nothing: rank 1 reads its control channel only
  between ticks.

The native timeline has one `engram_ahead` row per request, table and part (first chunk, second chunk), from its first
batch to its end, with the pages advised; `EngramStager::counters` counts them in `ahead_pages`.

**Measured** 2026-12-24, two Macs, resident 1214, unthrottled, served, thinking high, T 1.0, top_p 0.95, SSD tier off. An
unseen prompt arrives behind another prefill of 8,192 rows. Before each run its own pages are dropped on both Macs, all but
an even selection. ms, 95 % bootstrap interval; the wait is that of the row ops of the first two reads, slower rank.

*Pages as in normal use* (83 % and 69 % of a prompt's pages in memory on host-a and host-b, the medians of never-sent
prompts of 2026-12-23), each text once with and once without the hint:

| text | missing on host-b | wait without | wait with | first token earlier by |
|---|---:|---:|---:|---:|
| 8,192 rows, code | 0.93 GB | 66 | 0 | 62 |
| 8,192 rows, code | 0.76 GB | 42 | 0 | 70 |
| 8,192 rows, prose | 1.12 GB | 106 | 0 | −12 |
| 8,192 rows after a hit at 67,584, code | 1.02 GB | 222 | 0 | 219 |
| **mean** | | **109 [54, 183]** | **0** | **85 [9, 180]** |

The prose prompt's own prefill was 49 ms faster; why its first token still came 12 ms later is not known.

*Much colder tables,* as after a restart (2.1 and 2.5 GB missing on the two ranks, medians), 12 pairs of cold prompts of one
kind, one with the hint and one without:

| | without | with the hint | difference |
|---|---:|---:|---:|
| GPU idle before the consumers of the first two reads, slower rank | 345.9 | 4.8 | **−341 [−430, −252]** |
| time to first token | 5,646 | 5,270 | −376 [−480, −269] |
| the prompt's own prefill | 2,951 | 2,584 | −367 [−470, −260] |

- **The row op's 350 ms deadline** was reached by the first read in 5 of these 12 trials without the hint, with it never. A
  job gets there from about 38,000 to 40,000 new pages (0.6 GB): every one up to 37,900 finished in time, none from 39,800
  on did. The op then stops the job and reads the rest itself.
- The hint ended 0.3 to 2.0 s before the slice began, at 126,000 to 201,000 pages per second. The row ops of the prefill
  running meanwhile never waited, and its staged reads took 1.5 ms longer [0.1, 2.7].
- The second read gained nothing: a waiting prompt runs in slices of one chunk, so its first slice carries that read.
- After a hit at 112,640, beside four decoding streams (6 pairs, tables as cold, chunks still cut on the grid), the first
  slice's row ops waited 174 ms less [97, 251] and the first token came 228 ms earlier [59, 411].

**Decode beside a hint** (2026-12-24, pages as in normal use): two prompts wait beside the same running streams, one with the
hint and one without, and are then prefilled; 3 pairs. A cycle under a hint is compared with cycles of the same number of
rows without one.

| streams decoding | cycle | lost per cycle | lost over three hints | longest single delay | read wait removed per prompt |
|---|---:|---:|---:|---:|---:|
| eight, at most 1.2 cores of other load | 60 | 2.4 | 71 [42, 104] | 8.7 | 153 [98, 204] |
| one with priority, 5 to 12 cores of other load on host-b | 20 | 1.0 | 144 [99, 193] | 6.6 | 207 [141, 302] |

- The streams get back more than they lose: they stand still while the waiting prompt is prefilled, and that takes less time.
- The load probably makes both figures of the second row too large. A lone stream without priority should meet a hint for
  one or two cycles only, because the prompt gets its turn (not measured).
- The eight streams ran with prompts of 512 tokens and `--no-vision`, and the Engram tables on host-b had been emptied
  before: this does not show that eight streams always fit in memory.
- **Not measured:** a warm prompt of 8,192 rows and one of 512 rows on an idle server (the client of that run failed before
  them). Without a prefix hit neither is ever named, so no page is read ahead for them. One pair of a cold prompt there
  differed by 45 ms to the first token with nothing read ahead in either run: the noise of a single pair.

**Output:** the four texts of the first table gave equal tokens, logprob bits and cache digests with and without the hint and
on both ranks, in two runs. The regression gate passed.

#### Split Engram reads (2026-12-23)

With two exchanging ranks, each standalone prefill chunk (tails too) stages and reads its own rows per
Engram table and issues two extra gathers: weight bytes then float32 scale bits. Expect eight extra gathers
for 8,192 rows on 1214 (two chunks, two tables). A failed, late or missing staging read falls back to the mmap; a peer
stall during the exchange is a JACCL failure (60 s without progress, exit 6, §7). The native timeline adds
`engram_retain` (peer rows copied into the ring, bytes including scales) and `engram_retain_queue` (enqueue
to CPU-stream start, including any wait behind reads and gathers). Decode, verify and batched prefill still
read locally, using retained rows on hits. See docs/design.md, "First-slice Engram reads", for measurements.

With vision enabled on 1214, two uncached prompts (2,048 then 131,072 tokens, 256 generated each)
put minimum available memory at 66.1 / 53.1 GB on host-a / host-b in 250 ms samples. Admission for the
long prompt needed 25.0 of 45.6 GB. In a separate cold run with rank 1 stopped during staging, rank 0's
Engram weight gather (4,697,856 bytes) reported no progress for 60.002 s and exited 6. The launcher
ended 66 s after the stop. A subsequent `jaccl-bench --with-tp` reused the full queue-pair capacity.

#### Prefill MoE at long prompts (2026-12-17)

**Two-Mac attribution** (`probe prefill --parts prefill,sums --variants own,skip,gate,sort`, one natural-text prompt of
repository text, 1 warm-up and 2 reps, 32,930 one rep; `leoctl quiet status` read `throttle 80 (schedule)` while `leoctl
run` reported its ranks unthrottled: quiet-window numbers, not for A/B), ms, p50 of the wall time per pass, both ranks
alike:

| prompt | own | skip | MoE half (own − skip) | gate − skip | sort − gate |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 1,460 | 748 | 712 | 37 | −9 |
| 4,630 | 1,686 | 809 | 878 | 18 | 8 |
| 16,630 | 5,051 | 2,403 | 2,647 | 344 | 11 |
| 32,930 | 9,781 | 4,803 | 4,978 | 486 | −43 |

The differences are not additive costs: timed alone the router is about 80 ms of GPU time per 16,630-token prompt and
the sort 17 ms (one Mac, docs/kernels.md). In a traced 16,630-token pass (5,091 ms) the GPU was idle 8 / 13 ms (rank 0 /
rank 1), and of the 200 MoE sums' 631 / 605 ms, 140 / 127 ms had no compute pass running. Real 4,096-row chunks touch
297–330 distinct experts per layer on average.

**The `staged` plan served** (docs/kernels.md, "Real-route attribution and the staged plan"; 2026-12-18, unthrottled,
the 8-session protocol above), median `prefill_ms` of 32 requests per arm:

| prompt tokens | before | staged plan | change (95 % CI) | sessions faster | Mann-Whitney (one-sided) |
|---:|---:|---:|---|---:|---:|
| 4,630 | 1,772 | 1,730 | −41 ms (−2.3 %), −82 to +15: within noise | 7 / 8 | p 0.10 |
| 16,630 | 5,129 | 5,008 | −121 ms (−2.4 %), −267 to −60 | 8 / 8 | p 0.0002 |
| 32,930 | 9,942 | 9,637 | −304 ms (−3.1 %), −528 to −136 | 8 / 8 | p 7e-6 |

- Under the range rule above only 1 / 2 / 3 of 8 sessions won (5 were wanted); it was adopted on the pooled and rank
  tests at the two longer lengths. Wilcoxon over the sessions: p 0.148 / 0.0078 / 0.0078.
- Greedy decode was 0.3–1.5 % slower on the medians (plain 11.20 against 11.04 ms per token at context 1,024, 11.39
  against 11.36 at 16,384; d5 cycles 17.01 against 16.92 and 17.28 against 17.18; n = 9 per arm), with overlapping
  ranges. The decode path does not reach the changed code; a residual difference under 1 % is not excluded.
- QET parts A–C passed with the ranks bit-identical. One night, one pair of Macs, one corpus of repository text.

**The faster weight decode and split short tiles served** (docs/kernels.md, "Weight decode and short tiles";
2026-12-23, unthrottled, resident 1214, thinking T 1.0, top_p 0.95, cap 16, no prefix hits). Two order-balanced blocks
per row; each arm first ran an untimed pass over other wordings of the 8,193-token prompts or over the longest
prompts, and the Engram tables' residency at the start of the two arms' timed requests differed by at most 0.6 points
(of 10 to 24 %). Rank-0 `prefill_ms`, pairs of the same prompt:

| prompt tokens | pairs | before | after | median paired change | range of pairs, ms | faster |
|---:|---:|---:|---:|---|---:|---:|
| 47–86 | 48 | 121.6 | 112.8 | −6.9 ms (−5.9 %) | −16.4 to −4.7 | 48 / 48 |
| 4,630 | 8 | 1,622 | 1,549 | −64 ms (−4.0 %) | −172 to −58 | 8 / 8 |
| 8,193 | 32 | 2,368 | 2,280 | −86 ms (−3.7 %) | −131 to +48 | 27 / 32 |
| 16,630 | 4 | 4,854 | 4,631 | −223 ms (−4.6 %) | −324 to −193 | 4 / 4 |
| 32,930 | 4 | 9,478 | 9,102 | −371 ms (−3.9 %) | −417 to −357 | 4 / 4 |

- The two 8,193-token blocks gave −56 and −106 ms; the minimum set beforehand was 32 ms in each. The new build ran first
  in the first one, and its first timed repeat was slower than its second.
- Two earlier blocks at the longer lengths are left out: their prompts shared a prefix, so they hit the prefix cache.
- `leoctl run -- regression` passed: prefill and decode digests equal to the baseline on all three prompts, the ranks
  bit-identical. Available memory stayed above 45 GB on both Macs, alike in both arms.

The cumulative result of the long-prefill work and the retired overlap candidates: docs/design.md, "Decisions and
negative results".

### Prefill baseline and time budget

Three tools measure served prefill on text the server has never seen: `tools/prefill-profile.py` makes the prompts,
sends them and reports, `tools/engram-pages.py` counts the Engram tables' resident pages, and `tools/prefill-budget.py`
splits a traced launch into GPU work and waits. Their docstrings have the full rules; `--self-test` checks each without a
server. `leo-rank storage-bench`, at the end, gives the SSD's ceiling.

**Prompts.** Written once and offline; the output goes under `<data>/workloads`, never into the repo:

```sh
PY="uv run --no-project --python 3.12 --with tokenizers==0.23.3 python"
$PY tools/prefill-profile.py workload --out F.jsonl                 # the baseline: sets 1-3 and trace; prints the sha256
$PY tools/prefill-profile.py workload --group grid --without F.jsonl \
    --set 'g1=8192:code*4,67584/16384:json*4' --out G.jsonl         # another experiment: [HIT/]ROWS:KIND*N
```

The text comes from the crates of a pinned Cargo.lock and a pinned Rust toolchain's docs, with `--group` also from that
toolchain's library sources and a pinned CPython, so the same command gives the same file. A missing source stops it and
is named with the command that installs it. The groups share no crate, book page or module; use one group per
experiment. Token counts are exact: `run` stops at the first prompt whose prompt or cached count differs from the file's.

**A launch.** On the lock host, inside a lease (`leoctl acquire --hosts all --timed exclusive --shm attach --timeout 1800
--duration 300 -- <script>`), start `leoctl serve --json --label L -- --prefix-ssd-gib 0` in the background (its PID:
`SERVE_PID`), wait for its `ready` event, then:

```sh
python3 tools/prefill-profile.py run --workload F.jsonl --set 1 --part a --out CLIENT.jsonl --budget 260
kill -USR1 "$SERVE_PID"; wait "$SERVE_PID"   # drains; when it ends, both ranks' files are complete and in the run dir
python3 tools/prefill-profile.py report --launch <run dir>:CLIENT.jsonl --json OUT.json   # soon: the spans are in Jaeger
```

`plan` prints the order without sending, `--cells` picks cells or records (with their warm-ups and contexts),
`--cold-only` leaves the warm twins out, and `--budget` stops between requests. Requests run one at a time: thinking, T
1.0, top_p 0.95, 16 tokens.

**Cold and warm.**

- Text is cold once. A sent record is used up for every later launch, also a failed one; a number put in front of old
  text does not make its Engram rows cold again. Keep a list of what was sent.
- A record's warm twin differs in one number of two tokens, so it misses the prefix cache for every measured row but
  reads the same Engram rows, now in the page cache. It runs after about 100,000 other rows where the set allows it:
  the ranks also keep recent peer rows in memory.
- Cold is the natural state, not an empty cache: common n-grams are resident, and how many depends on what the Mac did
  before. The client's first line records both hosts' resident pages; compare launches only with that in hand.
- The twin always follows its cold request, so drift within a launch is part of their difference.
- With the SSD tier off, a launch cannot hit an earlier launch's blocks and writes none beside the Engram reads. That is
  not the served default.

**Caution: the admission step at 131,072 tokens.** A prompt above it, however much of it is cached, is priced by the
fallback unless its size was measured ("Hits past the envelope", section 8). The
fallback ("Cold and warm prefill peaks", there) asks about 30.5 GB instead of 25, the free room of the default 4 GiB
prefix memory tier included. An 8,192-row suffix on a 129,024-token context crosses it. On 2026-12-23 two launches with
30.4 and 30.2 GB usable refused such a request with **413**, after their context had been sent, so that text was spent.
`budget=` in rank 0's `admission memory` log lines is what was usable before that request, and it can fall: the lines of
those contexts still had 32.6 and 30.7 GB. Since 2026-12-24 such a hit has a price of its own at the 4 GB cache limit and is
admitted, but with an MLX cache of 4 GB instead of 20: for timings compare `cache_limit=` in those lines, or keep contexts
at 67,584.

**What the report's fields hold.**

| Field | Contains | Leaves out |
|---|---|---|
| prefill, rank 0 (`prefill_ms`) | the first slice's start to the last one's end, the 128-row replay included | restore, vote, queue |
| prefill, rank 1 | the same interval of its own spans | – (rank 1 has no request row: no queue, first step or TTFT) |
| rows/s | the suffix's rows over `prefill_ms` | the replay's rows, though not their time |
| queue | the wait for the engine, the prefix plan included | tokenizing (`encode`) |
| rest | the server's TTFT less encode, queue, restore, prefill and first step | |
| chunk wall | a chunk's first submit to its drain; two chunks overlap, so walls do not add up | |
| since rank 0 / 1 | the time since the chunk before drained; these add up | |
| read MB | physical bytes the rank's process read from the request's start to its end, the 16 decoded tokens' reads included | the other rank's reads |
| new pages | table pages that became resident meanwhile, whoever read them | pages evicted again before the request ended |

`report` refuses a request with other token counts than planned, with company as it started, with a throttle, or with a
rank or one of its prefill or restore spans missing. It refuses the whole launch when another request ran between the
client's first and last one, or a later one did not start alone or has no row; refused ones (413) do not count.

**Page counts and eviction.** `tools/engram-pages.py snap FILE...` prints the resident pages of any files (`mincore`; it
faults nothing in). `evict --yes FILE...` drops their clean pages for a worst-case arm, without sudo and also while
another process maps them. Everyone's next read of these files is then cold: announce it, and only do it inside your own
exclusive lease.

**Time budget.** Start the server with `LEO_TIMELINE=1 LEO_TIMELINE_PASSES=1 LEO_TIMELINE_MAX_EVENTS=16000000`, send
the set `trace`, stop it with the same SIGUSR1 (both ranks finish writing), then run the command below. That set wrote 2.8
million rows per rank on 2026-12-23, without the `gpu_dispatch` rows, which add about 0.5 million (estimate): close to the
default cap of 4,000,000, far from this one.

```sh
python3 tools/prefill-budget.py <run dir> --client CLIENT.jsonl --cache DIR --md OUT.md --json OUT.json
```

Every slice is split exactly, on each rank, into G (some compute encoder at work), spin (only a fence spin) and idle.
G comes from the encoders' envelopes, never from command buffers, and includes stalls inside a kernel. Spin and idle are
charged to the latest blocker the trace proves: Engram row op (its wait for the staged job apart), gathers, rank sums
(transport or peer late), host, hand-offs. "Late" means the work was committed and released and the GPU did not start
it: no cause is known. The report
also has every Engram read, the sums by class, GPU time per half-layer and host time.

- A charge is what the GPU waited for, not what removing it would save.
- Halves can overlap on the GPU, since only the attention or MoE itself waits for the other chunk (docs/design.md
  section 6, "The two prefill chunks in series on the GPU"): their shares add up to G by splitting overlaps evenly,
  their spans do not add up.
- Traced times are diagnostic; take served times from an untraced launch.
- An incomplete capture is refused, as in `tools/prefill-overlap-report.py`, whose clock alignment it uses. That tool
  labels sums by assuming full chunks and one tail, so use this one for prefix hits.

**Storage ceiling.** `leo-rank storage-bench` reads random cold rows of the Engram tables on each Mac, at the same time
and without GPU or weights:

```sh
leoctl acquire --hosts all --timed exclusive --timeout 1800 --duration 150 -- leoctl run --label storage -- storage-bench
```

It compares `fault` (copy out of the mapping), `advise` (`madvise` for all pages on one thread, then the copy: the row
op's way without a job), `pread` (buffered reads) and `direct` (`F_NOCACHE`, 256 B rows and 4 KiB to 256 KiB windows) at
1 to 128 threads. Each rank's log has a table and JSON lines:

| Line | Contains | Leaves out |
|---|---|---|
| `storage_bench_cell` | a cell's reads/s, device MB/s and latencies over all its blocks | the rate, when `too_short`: under 256 reads or 50 ms |
| `storage_bench` | one block's reads, time, latencies and `device` bytes (the process's disk reads, read-ahead included) | a rate |
| `storage_bench_end` | blocks skipped, bytes left in the page cache (`warmed`) | |

- Only pages that are not resident are read, and none twice in a run. It writes and evicts nothing, but by default leaves
  up to about 5.5 GiB of table pages cached per Mac (`--warm-cap-mib`, 6 GiB): run it after cold measurements, not
  before.
- `direct` at size 0 still reads whole 16 KiB pages. macOS serves cached pages from the cache, `F_NOCACHE` or not.
- It is a ceiling: nothing else uses the SSD, the GPU or the links meanwhile.

### Decode timeline

Build the release binaries and `cargo test -p leo-rank --release --test http_e2e --no-run --locked` before
acquiring. Set `TB` to the printed test executable and use the rank 0 SSH alias from the local config:

```sh
TB="$TEST_EXE" leoctl acquire --hosts all --timed exclusive --shm attach --timeout 1800 --duration 1800 -- \
  bash tools/batching-session.sh --only timeline "$PWD" "$RANK0_SSH"
```

The sweep uses resident weights and checks the live quiet status; it will not run with a throttle. `runs.tsv` indexes
its launches. The plain serving runs use short streamed code requests to bound trace size;
the run at the shipped defaults separately records batched DSpark cycles.
The probe runs include a trace-off/trace-on/trace-off comparison to check the cost of recording. The `Identity`
control uses the same shapes and local shards without exchanging data: it does not produce valid model output or
necessarily take the same routes as TP. TP minus Identity is a wall-time comparison, not a sum of measured GPU waits.

`LEO_TIMELINE=1` on `leoctl run` or `leoctl serve` enables the rank-local trace files; `LEO_TIMELINE_MAX_EVENTS=<n>`
beside it raises the native timeline's cap of 4,000,000 rows (a three-set serving pass at 1, 4 and 6 streams
reached it). Serve captures should be drained with `SIGUSR1` on the launcher so both ranks can finish writing. With
a completed run directory, render:

```sh
python3 tools/timeline-report.py --rank0 "$RUN_DIR/rank0" --rank1 "$RUN_DIR/rank1" --out "$OUT_DIR"
```

The rows are listed in `leo-engine` `timeline.rs`. A batched DSpark cycle is one `serve_apply_spec` tick (`bytes`: its
sequences), with `serve_spec_batch_prepare` (each member's cycle state and limits), `serve_spec_batch` (the model
call; `aux`: the tokens emitted) and `serve_spec_batch_judge` (judging and reporting the tokens) inside it; within the
model call the rank model records one instant `serve_spec_model_<phase>` per phase of `Cycle::step_batch` (`begin`:
depths, uniforms and the keep-count reads; `verify`: building and queueing the verify blocks, `bytes` their count;
`prepare`: the prepared draft pass; `read`: the wait for the host read; `settle`; `draft`: the after-read draft pass;
`finish`: the records and the depth policy), `bytes` the call's sequences and `aux` the phase's host wall time in
µs. A DSpark cycle alone is `serve_spec_cycle`. `tools/batching-report.py` builds the cycle split of section 8,
"Batched DSpark serving" from these rows.

The report includes a bounded SVG and Perfetto/Chrome trace. For longer captures, use `--from-ns` and `--to-ns`
to align and render one window in rank 0's uptime clock. Alignment uses matching RDMA post and receive completion
sequence numbers and reports a causal offset interval, not a symmetric-latency assumption. CQE stamps measure when
the host reaped a completion, not when bits reached the NIC. Metal command-buffer spans give GPU execution envelopes;
they do not show dispatch boundaries, occupancy, DRAM traffic or the wait time inside a collective kernel (the
optional compute-pass rows below split a buffer into its encoders, still not into dispatches). The
isolated stage probes use analytic byte counts; their effective GB/s is not a hardware bandwidth counter.

The native timeline also lists what each command buffer holds: one `gpu_op` row per primitive encoded into it
(its name from a `gpu_op_name` row, its dispatch count), with the waits encoded into it: fast-fence wait kernels,
shared-event waits, and an encoder's fence waits on an earlier encoder, which name the buffer that encoder belongs to.
A `gpu_dispatch` row per dispatch gives its pipeline, grid and automatic barrier. On MLX's CPU streams it stamps when
a fence value is set and when a wait returns. The rows are host stamps taken while encoding, not GPU execution times.
`cpp/tp/timeline.h` in leo-mlx-sys defines every native row.
`gpu_dispatch` rows count toward `LEO_TIMELINE_MAX_EVENTS`: about a fifth of a traced served run, which can pass the
default cap.
`timeline-report.py` resolves the op names, and its duration table lists `gpu_op` by op.

`tools/verify-gate-report.py --rank0 "$RUN_DIR/rank0" --rank1 "$RUN_DIR/rank1"` finds the first command buffer of
each verify on both ranks. That buffer is the Engram gate: it releases the CPU stream, on which the verify's Engram
hashes and row reads then run without the GPU. The tool matches it to the start of the verify's first hash. For each
verify it reports the buffer's span and what its GPU end follows: JACCL gathers, earlier buffers, and, when the
per-buffer rows are on, the waits encoded in it. It also gives the rank difference, and rank 0's wait at the gate
sum as an estimate of the cost (`--self-test` checks it on synthetic rows).

The same report separates the math of the last Engram hash before the rows from its page advice, and the first row
read's advice from copying and scale decode. The verify's hash gives no advice; captures from before 2026-12-25 have
some for one stream. These are CPU-worker execution stamps: wall time includes time off CPU; thread CPU time does not.
With `LEO_TIMELINE=1` the advice rows also count calls and page references, and sample up to eight pages per tensor
with `mincore` just before the advice. Pages can be counted more than once. This measures sampled mapping residency,
not I/O or cache misses. The probes perturb traced runs: advice sub-spans exclude them, but the enclosing hash and
row intervals include them. Compare cycle time with tracing off.

For a paired change, use `--only compare` with the same acquire bounds, `BASE_BIN_DIR` naming the instrumented
baseline release binaries and `BIN_DIR` naming the candidate (default `target/release`). The script syncs both
builds in one session and restores the previously deployed binaries and config. The comparison report checks `regression`,
served identity, batch NLL/logits and rank agreement. It measures probe and full serving at 1, 2, 4, 6 and 8 streams,
short serving at 4 and 6 streams, and collects the B = 4 timelines separately from untraced timing.

`probe stages --stage-set batch --rows 4` times the attention-side mix, router gate and plain batch head in
isolation. `--stage-set all` includes the usual verify stages and reports which projection and MoE choices a
real batch of those rows uses. The `nested_in` stages are not additional time on top of their parents. No stage
times the batched attention core and indexer on independent caches; the verify-stage versions use adjacent rows.
The isolated Engram measurement also uses adjacent history, not a separate history for each stream.

The envelope coverage, interval intersections and absolute post-skew percentiles in
[kernels.md](kernels.md#four-row-decode-timeline) are computed from the raw rank-local JSONL, not from the
rendered window (which omits events crossing its edges). The trace exposes application SSE yields, not socket
timestamps.

#### Compute-pass timestamps

Set `LEO_TIMELINE_PASSES=1` beside `LEO_TIMELINE=1` (leoctl forwards that exact value, and only with the timeline;
alone it is ignored with a note on stderr) to time each compute encoder MLX creates on the GPU. Metal's legacy
stage-boundary counters (`MTLCounterSampleBuffer` attached through the pass descriptor; no Metal 4) sample the GPU
clock where the encoder starts and ends. MLX's batching is unchanged: no encoder or command buffer is added or split,
and an encoder that is not sampled is created by MLX's own call (the pass hook in
`crates/leo-mlx-sys/mlx-patches/README.md`).

Each `gpu_compute_pass` row is one encoder's envelope: every dispatch in it, including fast-fence spin kernels, not
per dispatch. `id` is the command buffer (as `gpu_commit` and `gpu_command_buffer`), and `bytes` is the encoder's
ordinal in it from 1: the `bytes`-th `gpu_encoder_end` row of the same id, whose preceding `gpu_op` rows are the ops
encoded into it. Encoders of one buffer that do not wait on a fence between them can overlap on the GPU. Samples are
resolved in the buffer's completed handler and are kept only when both were written, are ordered, and lie inside
the buffer's `[GPUStartTime, GPUEndTime]` within 1 µs (the samples sit one GPU timer tick, 41.7 ns, from those
bounds). Nothing is clamped. `timeline_pass_clock` rows hold `Device::sampleTimestamps` pairs (CPU ns, GPU
timestamp). On the M5 Ultra the GPU timestamp is the host clock in ns, and the CPU and GPU values were equal in every
pair seen so far. Readers can check that per capture.

There are 2048 sample pairs (the device's 4096-sample buffer limit), one per encoder in flight. With none free, an
encoder runs unsampled and `timeline_pass_drop` counts it. Passes that fail validation are counted in
`timeline_pass_invalid`. `timeline_pass_end`, before each `timeline_end`, totals passes, drops and invalid passes.
Drops and invalid passes leave the capture complete (`timeline_end.aux` does not include them), but those encoders
have no row. Pass rows count toward `LEO_TIMELINE_MAX_EVENTS`: about one more row per command buffer. When the
device cannot sample, `timeline_pass_start` has id 0 and the reason in `aux`, and nothing else changes.
`cpp/tp/timeline.h` defines the rows.

Cost, measured 2026-12-16 on one Mac, unthrottled (`prefill_trace`, reduced model, `Identity` collective, 128 and 512
rows): the passes add nothing measurable over the timeline itself, which costs up to 3% there (512 rows, `own`: 147.33
ms off, 148.20 with the timeline, 148.06 with passes). 11,030 encoders in 10,052 buffers were all recorded; the passes
cover 93.9% of their buffers' summed GPU spans. Many tiny encoders cost more: about 10 µs more GPU time each in a
synthetic buffer of 2000 (approximate: another GPU process was active). The two-Mac numbers are not measured.

#### Instruments signposts

Set `LEO_SIGNPOST=1` on `leoctl run` or `leoctl serve` to forward that exact value to both ranks. Signposts
do not require `LEO_TIMELINE`; enable both when you want to join to timeline JSONL or inspect actual GPU
execution times. In Instruments filter the `leo` subsystem and the rank process on each Mac:

- **`host`**: `serve_request` (admission to removal, on both ranks), `serve_schedule`, `serve_apply_prefill`,
  `serve_apply_prefill_batch`, `serve_apply_decode`, `serve_apply_spec`, `serve_prefill_slice`,
  `serve_prefill_batch`, `serve_batch_model`, `serve_pick_read`, `serve_spec_cycle`, and `serve_spec_batch`.
  `verify_model` measures the host verify trunk; the batched serving path also marks its measured verify phase
  with a `serve_spec_model_verify` event (its duration in µs in `aux`). `moe_bearing_pass` is one host envelope
  for the forward pass's interleaved layer work (including attention and any host waits), **not** the time
  spent in the routed experts alone. There is no per-layer signpost. `jaccl_all_sum` and `jaccl_all_gather`
  bracket sampled CPU communication-stream calls.
- **`gpu`**: `gpu_command_buffer` begins on the host immediately before MLX commits the buffer and ends in
  its Metal completed handler. It includes submission, queueing, GPU execution and possible callback lag. It
  cannot be back-dated to GPU start; for Metal's reported execution envelope use `GPUStartTime` / `GPUEndTime`
  in the `gpu_command_buffer` row of `native-timeline.jsonl`. A sampled `tpc_all_sum` spans encoding that sum
  to completion of its **containing buffer**, not the sum kernel alone. Each collective kind emits the first
  and every 64th after it; no signposts at the individual message or CQE sites.
- **`clock`**: `leo_clock_sync` gives the rank, PID, mach-absolute ns (Leo's timeline clock) and
  `CLOCK_REALTIME` ns sampled back-to-back at startup and shutdown. The same markers are written to
  `$LEO_RUN_DIR/signpost-clock.jsonl` when the run directory is set. A forced termination may have no shutdown
  marker. Orderly stop closes any still-open interval with `truncated=1`; do not use those durations.

Apple pairs each instance with a process-local monotonically assigned signpost ID shared by its begin/end,
even across threads. For offline joins use the numeric **message fields**, not this pairing ID: `id` is the
serving control tick (admission tick for `serve_request`), command-buffer ID, JACCL call ID or first encoded TPC
sequence (plus 2³² if it is on link 1), as in the matching JSONL rows. Join serving rows by phase name, tick and
`request_id` when known, disambiguating by time; the model-only envelopes have no tick (`id=0`) and are joined
by time. Use the rank and PID from the clock markers to select the correct process. No tokens, prompt text
or other request contents are recorded, only IDs and numeric counts.

Start local recording **on both Macs before launching ranks** (under the usual acquisition procedure) to
catch startup markers; keep it running through the rank stop to catch the final markers. For example, on each
Mac, choose a separate trace path:

```sh
xcrun xctrace record --template 'Metal System Trace' --instrument os_signpost \
  --all-processes --time-limit 90s --output "$TRACE"
xcrun xctrace export --input "$TRACE" --toc
# Use the signpost table schema printed in the TOC (the name can vary with Xcode).
xcrun xctrace export --input "$TRACE" \
  --xpath "/trace-toc/run[@number='1']/data/table[@schema='$SIGNPOST_SCHEMA']" \
  --output signposts.xml
```

For a running rank you can use `--attach <pid>` instead of `--all-processes`, but that misses startup; keep the
recording through the shutdown marker. With exported timestamps converted to ns, subtract a marker's trace
timestamp and add its `mach_ns` to get the corresponding Leo uptime coordinate. When both markers are present,
compare the two offsets as an alignment check; the logging call occurs just after the clock sample. Apply this
separately per Mac. `wall_ns` supplies a wall-time reference, not precise cross-machine synchronization; for that
use the RDMA causal alignment described above.

When neither capture is enabled at launch, no Metal or JACCL instrumentation hooks are installed and signposts
take a disabled check, with no clock reads or allocations. On, the coarse intervals incur Apple logging and
tracking overhead (including a handler on every committed buffer); do not use the capture as an uninstrumented
speed result.

#### Xcode GPU capture

An opt-in `.gputrace` (Xcode's GPU debugger: encoders, dispatches, buffers, pipeline state) of **one warmed-up
iteration** of `leo-rank probe verify-kernels`, on the legacy Metal backend MLX uses: the ragged verify cycle's
attention and index kernels in one process with synthetic inputs, no TP group, no weights and no prompt. It is not a
timing tool: capture slows the iteration and holds memory. The TP verify path is not offered, because a capture
finalizes for seconds and a peer rank spinning in a collective would time out. Off unless `LEO_GPU_CAPTURE=1`.

Run it under `leoctl acquire` on the lock host, the only host that can be captured (`acquire` runs the command there;
the rank gate needs `MLX_RANK` to be that host's rank, 1 in the shipped setup):

```sh
MLX_RANK=1 MTL_CAPTURE_ENABLED=1 LEO_GPU_CAPTURE=1 LEO_GPU_CAPTURE_RANK=1 \
  leoctl acquire --timeout S --duration S -- \
  leo-rank probe verify-kernels --ctx 1024 --rows 2 --mix '' --out "$OUT.jsonl" --reps 3
```

- **Request**: `LEO_GPU_CAPTURE_RANK` is required and must be the `[[hosts]]` rank whose address this Mac owns, equal to
  `MLX_RANK` when set. `MTL_CAPTURE_ENABLED=1` must be in the environment at process start (Metal reads it once). A bad
  value, a limit without the opt-in, another command or a missing variable is refused at startup (exit 2), never
  dropped.
- **Scope**: after the probe's warm-up, one more evaluation of the first timed chain (`bq_all` by default; with `--attn
  mq` the first mq part) runs inside the capture. The timed reps are unaffected; the JSON gets a `gpu_capture` line with
  the trace path.
- **Limits**: exactly one `--ctx` and one `--rows` value and `--mix ''`, at most `LEO_GPU_CAPTURE_MAX_ROWS` rows
  (default 4, ceiling 8) and `LEO_GPU_CAPTURE_MAX_CTX` tokens of context (default 1024, ceiling 4096). The command above
  wrote a **286 MB** trace (2026-12-16, host-b); a 3+2-row layout on the reduced model's config 553 MB. Expect more with
  more rows or context (not measured at the ceilings), and keep `>= 24 GB` available: the capture holds the buffers
  until Xcode's writer finishes.
- **Output**: `<state>/gpu-captures/<unix seconds>-pid<pid>-rank<r>/capture.gputrace`, both directories `0700`, never
  overwritten, on the host that captured it (outside `<state>/runs`, so no log collection copies it). Open it with `open
  capture.gputrace`; replay needs a Mac with the same GPU family, here an M5 Ultra.
- **Sensitive artifact**: a trace embeds the contents of every buffer it touched. Keep it local, do not commit, upload
  or attach it, and delete it after use. Nothing cleans `gpu-captures` for you.

#### Serving versus decode-only (2026-12-04)

Batched plain decode, both ranks, no throttle, streamed HumanEval/MBPP requests with logprobs, prefix caching off,
`max_sequences` 8. A sustained four-row decode tick was 23.51/23.49 ms (rank 0/1, consecutive ticks p50), essentially
the probe's 23.47/23.48 ms. Per tick at B = 4 rank 0 spent (p50) 0.0012 ms in scheduling, 0.0113 in control send, 0.0004
in digest, 0.0067 reading the picks and 0.0089 sending token events; engine send to application SSE yield was 0.050 ms
per token event. The difference between served and probe rates is interposed prefill, smaller batches during ramp-up and
tail, not scheduler CPU or SSE: of 29.99 ms per token at four short streams, 7.59 ms were prefill, 3.26 ms other batch
sizes, 19.13 ms the target batch and about 0.02 ms everything else.

Tried in paired runs on 2026-12-04/05 and not adopted: one prefill slice after the decoder turns (median full-length
TTFT 866 → 450 ms at four streams, but aggregate 94.3 → 87.1 tok/s and the slowest six-stream request 2,018 instead of
1,468 ms), and two in-step variants without a repeatable throughput gain
([kernels.md](kernels.md#decode-variants-tested-and-not-adopted)).

### Decode operator profile

Where a DSpark cycle's time goes, operator by operator and at every dispatch boundary: for one stream (the `decode-`
tools) and for eight streams in one batched call (the `batch-` tools), a DSpark cycle's or a plain step. Measurement only.

**One process per comparison.** Two launches doing identical work differ by up to 0.9 ms per cycle, constant within a
launch, cause unknown (2026-12-23). So everything that is subtracted runs interleaved in one process, and the report tools
read one run at a time. Repeat a result by comparing the *differences* of two launches, never their times. Two fixed
fingerprint workloads in every round show how a launch compares; they correct nothing.

**Keep both Macs' CPUs idle.** A build or test on the build host ruins these runs: the arms are short and the ranks wait
for each other's host at every TP sum.

| Tool | What it does |
|---|---|
| `tools/decode-profile.py` | one stream, served: 12 fixed prompts and seeds, a serial client, the cycle mix by (depth, R, rows drafted for the next cycle) |
| `tools/batch-decode-profile.py` | eight streams, served. `workload`, `run`: fixed prompts, seeds and arrival order in three sets (`short`, about 16K and about 64K prompt tokens) and a client that keeps eight streams in decode until the first one ends. `report`: throughput, gaps, the mix by verify rows N, the 32-row cap, steps in N, repeatability, and with `verify-moe.jsonl` the routes. `report --versus`: plain launches against DSpark ones |
| `leo-rank probe decode-ops` | replays one of the serial requests in process to a cycle of `--class D,R[,draft rows]`, snapshots it, then runs the selected `--arms` once per round on it, in a mirrored random order; its recorded verify leaves the next draft's keys to the draft pass, unlike serving, which makes them beside the verify's gather |
| `leo-rank probe batch-ops` | the same arms (but `limits`, `fold`, `lean`, `--touch` and `--cycle-blocks`) on one batched call: replays the streams of a set, snapshots a call, and cuts blocks of several verify and draft row counts from that one snapshot |
| `leo-rank probe boundary` | K dispatches in a chain, on one Mac without weights: the cost of a dispatch, a barrier, an encoder split and a command-buffer split at the verify's launches |
| `leo-rank probe retention` | on one Mac with synthetic weights: how much faster production's dense projections read weights that were read or touched once, after 0 to 190 MB of other reads; and the touches alone |
| `leo-rank probe lagged` | on one Mac with its resident weights and no peer: two tokens as two one-row chains through plain decode's trunk, a layer of each in turn, against the two-row verify trunk on both; the report's `lagged` states the lag, the overlap and which sums each arm runs |
| `leo-rank probe ceilings` | read, multiply and pointer-chase rates at the decode path's shapes, on the resident weights; takes about 60 s |
| `leo-rank probe batch-ceilings` | the products of a batched block at 8 to 40 rows, on one Mac with synthetic weights in the checkpoint's formats: production's kernels beside MLX's and the tensor unit; and what limits the grouped `up` and `down` on served routes |
| `tools/decode-ops-report.py` | the tables of `decode-ops`, `boundary`, `retention`, `lagged` and `ceilings` (`--full`: also the long ones); `ops` can take minutes on a traced run |
| `tools/batch-ops-report.py` | the tables of `batch-ops`: `ops` (work in place, sets and closure, levels and steps by row count, kernels against each other, boundaries, where command buffers end, controls, sums, experts and weight passes), `static` (every dispatch of each layer type and stage) |
| `tools/decode-cycle-report.py` | from a traced served run of one stream: the cycle's period split into exclusive buckets, what overlapped, the counts, the GPU time by layer type and the TP sums |
| `tools/batch-cycle-report.py` | the same for eight streams, by N, with the GPU's whole wait for layer 1's Engram rows over all steady cycles (needs `LEO_TIMELINE_PASSES=1`; a cycle whose trace does not show it is left out and counted) and what is not part of it, the `madvise` calls, the graph work and the TP sums per link; for a `--decode plain` launch, the plain steps |
| `tools/spec-policy-replay.py` | chooses the one-stream speculation rule from `probe spec-policy` recordings: controls, a cycle's costs, tuning on training prompts, the frozen rule, the verdict on held-out prompts; `--self-test` |

One stream:

```sh
tools/decode-profile.py workload --out cases.jsonl   # copy it to the same path on host-a
leoctl acquire --hosts all --timed exclusive --shm attach --timeout 1800 --duration 300 -- \
  leoctl run --label ops -- probe decode-ops --workload "$PWD/cases.jsonl" --case short-0 --class 1,2 \
    --arms full,null,allstub,loo,sum-unit --passes verify,draft --rounds 30 --cycle-blocks 6
tools/decode-ops-report.py ops "$RUN_DIR"            # also: limits, ceilings; --json
tools/decode-cycle-report.py "$SERVED_RUN_DIR"       # served with LEO_TIMELINE=1 LEO_TIMELINE_PASSES=1

# host-b alone; MLX_RANK is its rank, which the lease gate asks for
leoctl acquire --hosts host-b --timed exclusive --timeout 1800 --duration 240 -- \
  env MLX_RANK=1 leo-rank probe boundary --out boundary.jsonl
tools/decode-ops-report.py boundary boundary.jsonl
# likewise: `leo-rank probe retention --out retention.jsonl`, then the report's `retention retention.jsonl`
# with its weights: LEO_RUN_DIR="$D/rank1", LEO_TIMELINE=1 and the buffer settings that `leoctl run` gives a rank
leoctl acquire --hosts host-b --timed exclusive --shm attach --timeout 1800 --duration 240 -- \
  env MLX_RANK=1 LEO_TIMELINE=1 LEO_RUN_DIR="$D/rank1" MLX_METAL_FAST_SYNCH=1 MLX_MAX_OPS_PER_BUFFER=32 MLX_MAX_MB_PER_BUFFER=512 \
  leo-rank probe lagged --workload cases.jsonl
tools/decode-ops-report.py lagged "$D"
```

Eight streams:

```sh
tools/batch-decode-profile.py workload --out batch.jsonl   # copy it to the same path on host-a
# in a lease, served with [serve] max_sequences = 8 and, for the long sets, the prefix cache in memory:
tools/batch-decode-profile.py run --workload batch.jsonl --out client.jsonl --sets 16k,short --cap 256
tools/batch-decode-profile.py report --launch "$RUN_DIR:client.jsonl"            # repeat --launch to pool launches
tools/batch-decode-profile.py report --versus --launch "$D_RUN:d.jsonl" --launch "$P_RUN:p.jsonl"
# served with LEO_TIMELINE=1 LEO_TIMELINE_PASSES=1; --also pools a second run
tools/batch-cycle-report.py "$RUN_DIR" --client client.jsonl --bands 16,17-20,17-24

leoctl acquire --hosts all --timed exclusive --shm attach --timeout 1800 --duration 300 -- \
  env LEO_TIMELINE=1 leoctl run --label batch-ops -- probe batch-ops --workload "$PWD/batch.jsonl" --set 16k \
    --min-cycle 40 --widths 2,2,2,2,2,2,2,2 --widths 6,2,2,2,2,2,2,2 \
    --arms full,repeat,loo,sum-unit --repeats 3 --closure --rounds 16 --trace-toggle --traced-rounds 16
tools/batch-ops-report.py ops "$RUN_DIR" --cpu cpu-a.txt cpu-b.txt   # `top` of both Macs over the launch
tools/batch-ops-report.py static "$RUN_DIR"

# the plain step; for batch-cycle-report.py serve `-- --decode plain` with both timeline variables
leoctl acquire --hosts all --timed exclusive --shm attach --timeout 1800 --duration 300 -- \
  env LEO_TIMELINE=1 leoctl run --label step-ops -- probe batch-ops --decode plain --workload "$PWD/batch.jsonl" \
    --set short --min-cycle 40 --kernels rule,native,slots --arms full,repeat,merge --repeats 3 --rounds 16 \
    --trace-toggle --traced-rounds 16

# host-b alone; about 4 GB, no resident weights
leoctl acquire --hosts host-b --timed exclusive --timeout 1800 --duration 240 -- \
  env MLX_RANK=1 leo-rank probe batch-ceilings --ops head --rows 8,16,20,24,32,40 --out head.jsonl
```

**Before a run counts.**

- **New kernels.** The first use of a build compiles its kernels, and a batched call meets new ones at each new N and
  draft-row count. Launch a new build once before the launch that counts.
- **Admission.** The memory guard credits what the MLX buffer cache holds, so a fresh server whose cache is still
  empty may not admit all eight streams (`need` and `budget` in rank 0's `admission memory` lines). Put a long set
  first, or warm the cache with an uncounted one. `report` leaves out a set that ran with fewer streams, and says so.
- **Trace rows.** A trace holds at most `LEO_TIMELINE_MAX_EVENTS` rows (4 million by default). One traced verify block
  of 16 to 21 rows takes 14,500 to 24,400 in `batch-ops`, and a served cycle with N ≥ 16 takes 25,000 or more: choose
  arms × traced rounds, or sets × `--cap`, to fit. A `batch-ops` run stops when its trace is full.

`--expect-trace RUN_DIR` (a complete `decode-profile.py` run) checks the replay's cycles against the served request's.
If they differ, the snapshot is labelled as the same prompt, seed and driver but not the served request's bits.

Right before every measured arm a *lead-in* runs: twelve 160 MiB reads, each followed by a two-row TP sum. It keeps the GPU
and the transport as busy as they are between live cycles, so that an arm does not start on idle hardware. It is outside
the arm's time and window.

The arms of `decode-ops` and `batch-ops`. A *copy stub* is one dispatch that binds the operator's inputs and copies
its recorded outputs, so the dependencies and everything downstream stay the same. The first run of every arm is
compared byte for byte with the plain block or the operator's recorded outputs. A difference stops the probe, except
for `sum-unit`, `relaunch`, `iso` and `hot`, which are left out and listed as not run. The arms from `natives` on
were made for batched blocks.

| Arm | What runs | What it shows, and what not |
|---|---|---|
| `full`, `repeat`, `null` | the block with the recording tap armed but idle, twice (`--repeats N`: more often), and with it off | the reference, the A/A noise, the tap's cost |
| `loo` | one operator replaced by its copy stub in every layer; a group of MLX primitives feeding a kernel is replaced as one. A group that writes a few rows into a growing cache buffer is replaced by the recorded buffer itself; groups of views only dispatch nothing and are left out | full − loo: wall time saved over a copy stub. Not the operator's duration: work hidden behind a concurrent dispatch does not show. Replacing a group (`group-loo`) can slow the block down, as for the Engram layers' `res_all` input: a negative value is not a gain |
| `--group NAME=KEY,KEY,…` | a named set replaced together, reported as `loo-set`; `LAYER:KEY` takes one layer only. Repeatable, independent of `--keys` | full − set, for operators that hide each other. Sets that share members are named and not to be added |
| `merge` | two adjacent dependent operators, once as two stubs and once as one stub (`--keys` names the second of the two); in batched blocks also `merge-pad`: one stub and a tiny dispatch beside it | two − one: what removing that boundary saves, with the work held equal. A pooled row sums the edges that every ordinary layer (the commonest kernel sequence) has, with its own interval. One dispatch fewer can also move the end of the command buffer, which is not the boundary's: `merge-pad` keeps the number of dispatches and, in the ordinary layers, those ends; in the layers with index work any arm shifts MLX's order of the many small operations a little. The report shows where the buffers end in each form |
| `ins-empty`, `ins-enc`, `ins-commit` | an extra barriered dispatch, encoder split or commit after an operator | the cost of adding one |
| `sum-unit` | a TP sum with the peer's partial already in place: the same staging and add, no exchange and no wait | full − unit: the exchange; unit − loo: the local staging and add |
| `allstub` | every tapped dispatch stubbed | the closure: full − allstub − Σ(full − loo) is a signed residual that stays unassigned |
| `iso`, `hot`, `stub-chain` | an operator alone over its layers' inputs, or one layer's inputs again and again; its stubs alone | time alone, and how much of it is reading weights that are not in the cache. `iso` orders its calls by a copy of their smallest input; `iso-links` runs exactly those copies, so iso − iso-links is the operator's own time. Records from before 2026-12-23 ordered them by another input: do not compare their `iso` with later ones |
| `stub-tiny` | `stub-chain` with outputs of one element | stub-chain − stub-tiny: the bytes that the stubs copy (`copied_bytes` of every arm) |
| `roof`, `roof-best` | a plain read of every byte that the kernel's passes read, repeats included, at the operator's launch or at the fastest one measured for that many bytes | a bound: the time of the bytes at the present number of passes. The grouped MoE's empty threadgroups are left out. For MLX's `quantized_matmul` the launch is derived from its source, not traced |
| `roof-once` | `roof` with every weight read once (batched blocks) | against `roof`: what the repeated passes cost |
| `loads` | the MoE's loads without the arithmetic; in batched blocks those of the grouped `up` and `down` | whether loads bind. No reduction over SIMD groups, no epilogue and no result written, so it may lie below an operator that neither loads nor products bind |
| `incache` | the kernel with its weights confined to a 64 KiB window (gate and head: 60 KiB) | the arithmetic path with its decode. Activations and results still move. Not available for MLX's kernels; in batched blocks for the grouped `up` and `down` only |
| `selector-given`, `given` | the MoE's up as two dispatches, the router's choice and the rest given that choice; the second one alone | what the choice costs inside the up |
| `skeleton`, `skeleton-zero` | the weight kernels, one key or `all` (without the folded mix + pair and mix + gate of the two-row verify, which have no skeleton), with their launch and bindings but only the first weight read of each lane, or none, then the recorded outputs | full − skeleton: reading the weights and multiplying; skeleton − skeleton-zero: the first reads; skeleton-zero − loo: the launch. `all` against the single keys gives a closure of its own |
| `relaunch` | an operator at another launch, in the block (`relaunch-…`) and alone (`iso-relaunch-…`); byte-compared with production. The MoE's up and wo_b with 2 or 1 matrix rows per SIMD group instead of 4 and as many times more threads per threadgroup (the folded wq_a / wkv already runs one row per SIMD group); wq_b with one head per threadgroup of 1,024 threads, 16 rows per SIMD group in four loops (`32x1024-4x4`) | full − relaunch, iso − iso-relaunch: what the launch shape alone is worth |
| `lean` | the two-row mixes on recorded coefficients, without the work that only these need (24 mixing columns, the Sinkhorn), in the FFN (`ffn`) or both sublayers (`both`) | lean − full: the most that running that work beside something else could save |
| `lean-bound` | `lean` in both sublayers without the attention's mix as a dispatch: its partial sums and mixed row are the recorded ones (`deep`), or the fold behind it makes them from the residual (`fold`) | bounds: neither computes the coefficients |
| `--touch LINES:WEIGHTS@PLACE` | nothing replaced; per layer one dispatch that reads a word per 128-byte line of wq_b, wo_a or wo_b: the `next` lines that the layer will read, those of an `other` layer, half the trunk away, or `none`. In a command buffer of its own, submitted a layer `ahead` or behind an operator (`KEY+N`: for the layer N after its own), or in the block's, beside the operator and waiting for what it waits for (`in:KEY+N`) | next − full: what it saves; next − other: the cached lines' part; next − none: the reads; and, for command buffers of their own, in which layers the block went on beside them |
| `fold` | one row through the verify trunk (separate dispatches and sums) and through plain decode's fused trunk, each up to its final norm; a `fold_check` record says whether the hidden states are bit-equal | verify − plain: what the fused trunk saves at R = 1, less what the verify's norm saves: one dispatch (`leo_draft_last`), where plain decode runs MLX's chain. Differences from before that kernel are larger by its saving: 43 µs in a two-row verify (2026-12-24, docs/design.md section 6), not measured at one row |
| `limits`, `cadence` | the block under other MLX buffer limits (`--limits OPS:MB,…`), or committed every 1, 4 or 8 layers | differences to the served 32:512 |
| `--cycle-blocks` | four consecutive real cycles per setting | the live cycle beside its passes; the first cycle after a switch is left out |
| `natives` | every group of MLX primitives replaced at once | full − natives: MLX's own work beside the kernels |
| `hollow` | the kernel's grid, groups and bindings without the work | the launch, with the empty threadgroups of the grouped kernels |
| `variant` (`iso-variant` alone) | the grouped `up` with at most H routes per weight pass and R rows per SIMD group (`up-HrR`), or `down` with 8 routes (`down-8`); byte-equal to production | full − variant. `plan` stays as it is, so its cost at another limit is not in the arm |
| `moe-subsets` | the grouped `up` and `down` alone on subsets of the rows of the verify block with the most, chosen for few or many weight passes | within one row count, the cost of a distinct expert and of a repeated pass; across row counts, of a route |

On batched blocks `roof`, `roof-best`, `roof-once`, `loads`, `incache` and `hollow` have run only in the tests, on the reduced
model: check their records before using them on the real one. For the grouped `up` and `down`, `batch-ceilings --part routed`
ran all of them but `roof-best` on served routes, with synthetic weights.

**Read `allstub` and the skeletons in GPU time, not wall time.** They leave the GPU so little work that it waits for the
host, and wall time then measures the encoding; for the same reason the single savings do not add up in wall time. With
`LEO_TIMELINE=1 --trace-toggle` the middle third of the rounds is traced, and `ops` states each closure's residual twice:
in wall time from the untraced rounds, and in GPU-busy time, the union of the command buffers' spans inside the arm's
window, from the traced ones. Busy still holds waits inside a buffer (TP sums, fences). The verify also gets its GPU time
by layer type, from the end of the buffer with one layer's `hc_post` to the next one's. Plain decode does not commit
there, so the folds are cut at the ends of the buffers with the MoE's up; one table gives the ordinary layer of every
traced arm at both cuts. An interval needs six blocks (twelve rounds) of its own kind, so a traced closure needs
`--rounds 36`; with fewer the reports print the mean and "few blocks".

**Tags.** Every number in the reports carries one: *direct* (a time or count as recorded), *probe* (the difference an
intervention makes), *control*, *logical* (from byte or operation counts, not DRAM traffic), *inference* (combines rows
that were not paired, or rests on an observation by proxy such as a receive completion) and *estimate* (a static
prediction). Intervals are 95 % and simultaneous over a table; "unresolved" means inside the interval, not zero.

**Diagnostic only, never production time:** traced rounds and runs, one operator per command buffer, and anything run
under a throttle.

**Filling the time in which memory idles (2026-12-23 and 24).** Can the two-row verify read its next dense weights
(wq_b, wo_a, wo_b; 60.6 MB a layer) while something else computes? Two Macs, resident 1214, unthrottled; one replayed
served cycle (`--class 1,2`, position 275), arms interleaved in one process, sessions of two mirrored launches each;
bits equal. µs per ordinary layer over the unchanged block (312.2–313.2), first / mirrored launch, GPU time in the
traced rounds of rank 0; rank 1 agrees within 0.3. `repeat` stayed within ±0.4, unresolved. Half-widths are 0.5–1.9, but
2–6 in the mirrored launch of the first session (the first two rows and the two behind wq_b).

| `--touch` | `next` | `other` | `none` |
|---|---:|---:|---:|
| all three, `ahead` | +31.1 / +31.6 | +31.8 / +31.5 | +2.2 / +2.3 |
| all three, behind the MoE's up, for the next layer | +17.7 / +17.9 | +26.1 / +26.2 | −1.0 / −0.9 |
| wo_a and wo_b, behind wq_b | +2.2 / +2.8 | +16.4 / +16.9 | +6.4 / +6.1 |
| wo_a, behind wq_b | +5.8 / +5.7 | +10.3 / +11.1 | +6.3 / +6.5 |
| all three, behind `hc_post`, for the next layer | +6.5 / +5.7 | +21.6 / +21.7 | +1.5 / +1.7 |
| wo_a and wo_b, likewise | +0.9 / +1.5 | — | — |
| wq_b, likewise | +0.8 / +1.1 | — | — |
| wo_a, in the block beside the scores | +2.4 / +2.4 | — | +2.7 / +2.4 |
| wo_a, in the block beside P·V + merge | −0.1 / −0.7 | — | — |
| wo_b, in the block beside P·V + merge | −1.6 / −2.0 | — | — |

- The lines help where they arrive in time (`next` − `other` is −15 to −16 µs behind `hc_post`), but reading them costs
  more than they save (`next` − `none` +4 to +5 there).
- In command buffers of their own the touches do not always run beside the block: 23 % of the ordinary layers behind
  wq_b and 27 % behind `hc_post` ran one after the other. Counting only the others, the best is wo_a and wo_b behind
  `hc_post`, −2.6 / −2.0 (a diagnostic: it picks layers by what happened in them).
- `probe retention`, one Mac, synthetic weights: a layer's three weights take 80 µs to read. Reading them once before
  saves 28.6 µs with nothing read in between, 22–23 after 40 MB of other reads, 14–15 after 60 MB, and nothing that
  resolves after 190 MB. A touch of a word per line saves 22.7 µs at 0 MB and takes 32–34 µs alone.
- Without the coefficients' work the FFN's half saves 3.1–3.6 µs and both halves 2.4–2.9. `deep` saves 7.2–7.8
  (0.28–0.30 ms of a 14.8 ms verify, wall), but leaves out work that needs the residual of the sublayer before. `fold`,
  which does that work inside the pair, saves 6.79 ± 0.36 / 6.64 ± 0.25 (0.24 ms).
- wq_b at `32x1024-4x4` takes 1.30 / 1.25 times production's GPU-busy time alone (1.24 / 1.24 by wall time; the chains'
  copy stubs taken off), and +2.4 / +2.2 µs in place.
- `probe lagged`, one Mac, first / mirrored launch, µs per ordinary layer: `merged` 297.7 / 297.4 (`repeat`: 1.001 /
  0.999 of it, ± 0.002), `merged-sums` 312.6 / 311.9, `one` 233.5 / 232.8, `two-same` 371.5 / 369.6, `two-other` 384.8 /
  375.7, `two-serial` 467.3 / 466.5. `two-same` is 1.25 / 1.24 ± 0.07 of `merged` and 1.19 / 1.19 ± 0.06 of
  `merged-sums`; its second chain ends a layer about 210 µs behind the first and runs 71–74 % of its time beside it.

**Batched blocks (`batch-ops`).**

- **One snapshot, many blocks.** The streams join in one call and run real calls. The first call from `--min-cycle` on
  is taken that has the wanted rows, a prepared draft for every stream and no cache buffer that must grow; when none
  is found, the error gives the reasons. `--rows N` trims it as production trims a call to its cap, `--widths` to the
  given rows per stream (the widest go to the widest streams); without either the call is cut as it ran. Only rows are
  dropped: tokens, caches, routes and drafts are the same in every block. With fewer than sixteen rows some stream
  verifies no draft, which a running stream never does: such blocks show a kernel's steps, not a served call. One
  snapshot is one call: the spread between rounds says nothing about other calls.
- **The same snapshot in another launch.** `cycle` in the `snapshot` record is the call that was taken; `--min-cycle`
  with that number takes it again when the wanted shapes allow it. Check that `cycle`, `pos` and `uncapped` agree.
- **Draft passes** (`--passes draft`) follow the verify of `--draft-on` rows. `--draft-rows N` puts as many streams at
  the full depth as N takes and the others at one; other N are refused.
- **Names.** An operator runs in chunks of rows, or on another kernel, at other row counts. `--keys` and `--group`
  therefore take the census's `op` (`wq_a+wkv`, `wq_b`, `wo_a`, `wo_b`, `gate`, `routed up`, `attention pv`, `index
  scores`, …), which stands for all its calls; `KERNEL#N` still names one, and a `-` may stand for a space. A group
  also takes `@ROLE` and `@STAGE`, with `.native` for the groups of MLX primitives that feed it and `.all` for both. A
  name that a block does not have is left out without a message: check the arms in the records. With explicit
  `--keys`, `sum-unit` needs `sums`.
- **MLX's own work.** Products that MLX computes (`mlx_quantized_matmul`, `mlx_sdpa`, `mlx_einsum`, `mlx_gemv`) are
  operators like any kernel. What remains (slices, concatenations, casts, a verify's window blocks off the tensor unit and
  cache rows) is counted per input in the census's `groups`, as graph nodes; the traced rounds show what was dispatched.
- **Closure.** `--closure` adds disjoint sets that together hold the whole block, and their `union`. In GPU-busy time,
  block − union − Σ(block − set) stays unassigned. Both lists of the `closure` record, operators in no set and in two,
  must be empty.
- **The price of a dispatch.** `--twice`, with `--closure`, adds two arms: `union` with an empty dispatch before every copy,
  which waits for it, and with one beside every copy. The report gives (arm − union) per added dispatch and per added barrier,
  and refuses when the traced counts are not exactly those of `union` plus one per copy. The price holds the command buffers
  that the added dispatches fill. Read it in GPU-busy time: the wall time of a stubbed block is the host's encoding.
- **The launch gate.** `tools/batch-ops-report.py ops RUN_DIR --cpu HOST_A HOST_B` (each Mac's `top -l N -s 1 -n 60 -o cpu
  -stats pid,command,cpu` over the launch; `--core-count` when the reporting Mac has another number of cores) judges the
  whole launch first and prints effects only when it passes; `--force` prints them as diagnostics. In every block and
  on both ranks: at most 1 ms of GPU idle (median of the untouched blocks), six pairs of rounds without a flagged
  reference, each reference's mean within max(1 %, 0.25 ms) of the mean of all four. Other processes may take four
  cores (median of the timed rounds) where every block has arms beside its untouched ones, or a block that differs only in
  its kernels (`--kernels`), since arms that alternate in one process share the disturbance, and three for levels alone or
  served runs. The table names the limit that applied.
  Above three, an accepted launch gives differences between its arms, no level of a whole block. A launch keeps the
  limit it was run under (`--cores 3`). What cannot be checked does not pass.
- **Rounds.** `--budget-s` counts from the launch, prefill and warm-up included. The report reads the traced rounds only,
  in pairs: `--traced-rounds` must be even.
  Lines over rows are fitted only within row counts where an operator runs the same kernels equally often; the `steps`
  table gives each change.
- **The projections, Engram's, the index queries, the shared expert and the head** run on the tensor unit from 9 rows, where the
  launch qualified (the ranks' logs say so; the census has `leo_native_…` kernels then, else tiles, `each_row` and
  `leo_head_rows`). Compare the two paths with `probe verify-batch --ragged-proj rule,tiles` (the shared expert goes with the
  projections), `rule,engram-rows` or `rule,query-rows` and `--ragged-head rule,rows`. The `batch-ops` runs of 2026-12-23
  and 24 are from before these changes, those of 2026-12-25 from after all but the index queries' and the shared expert's.
- **The index work of a verify** is one dispatch per step for all its streams with at least 1,023 tokens before the block:
  `compressor batch_project`, `compressor batch_row`, `index keys batch_key`, `kv rows batch_gather`, and on layer 20
  `index candidates` `batch_blocks`, `select` and `batch_expand`. `final norm` is one dispatch too. Runs from before the
  change of 2026-12-24 have MLX's operations there, as the plain step still has. The plain reads (`roof` and its forms) leave
  out the first four: they read a few rows of the cache slots that they bind.

**The plain step (`batch-ops --decode plain`).** The streams decode as the engine decodes them plainly, one row each. The first
step from `--min-cycle` on that grows no cache buffer is taken, and its tokens are checked against the live step's.

- `--rows` are numbers of streams: the first N of the snapshot (default: all). `--kernels` adds the same step on other kernels:
  `rule` is production's choice, `native` the projections (not the head) on the tensor unit, `slots` the routed experts route by route and
  `grouped` by expert, at any number of rows (production: route by route at two, grouped from three). A block that is another
  one runs once, as `rule` if it is that; the snapshot record's `same` names it. *Kernels against each other* subtracts the
  untouched blocks and says whether the routes stayed equal. The options for drafts and widths are refused.
- The requests are sampled, at the workload's temperature and top_p: there is no greedy plain step here.
- A block is `decode_batch` for the first `--rows` streams, two or more: the Engram hash and rows, the 40 layers, the head, the
  gather and the pick (token, logprob, finiteness) of every stream at its request's temperature, top_p and draw. Its input
  tokens are known, where a served step's come from the step before, still in flight: that wait, the lookahead and the host's
  reading are only in the served step.
- A step queues the index keys that it appended behind its layers, also those of streams with at most 512 compressed rows,
  which nothing reads yet; a block does too. Only the compressor's two products on a layer of ratio 2 where no stream completed
  a row are left to the next step: a block computes them at its own end, so it holds one step's work.
- On layers 2, 8 and 14 a stream's compressor completes a row every two tokens. `completing` is the number of streams that do in
  the step: with `--min-cycle` one higher it is the others' turn.

**Products alone (`batch-ceilings`).** `--part` chooses `projections` (whole operators) or `routed` (next paragraph). Every
operator has `production` (twice) and `read-once`. `wq_a+wkv`, `wq_b`, `wo_a` and `wo_b` have no more: production runs them on
the tensor unit from 9 to 32 rows, here also on a machine that does not qualify for it, and on the tiles at 8; `wo_a` gives
`wo_b`'s operand there. The operands are made beforehand, because production's kernels in front of these four write them since
2026-12-24; earlier records of `wq_a+wkv`, `wq_b` and `wo_a` contain a pack and do not compare. For those two paths against
each other see `probe verify-batch --ragged-proj`. The shared expert, Engram's
projection and the head also have `mlx`, the tensor unit on their weights in place (`native-TILE`) and its multiply alone
(`product-TILE`). Engram's `production` too is on the tensor unit from 9 to 32 rows since 2026-12-24, the shared expert's since
2026-12-25; records from before have `each_row` and the tiles there. Shared `down` contains a pack there that the verify does not
have. A TILE is activation rows x weight rows x columns per run, then the `s` SIMD groups that split the
columns; `-thin` (the head's) runs in the order of MLX's own kernel, but gives f32 where MLX's `matmul` rounds to bf16. An
arm whose calls do not wait for each other, or that takes less time than its link, stops the run. `MLX_RANK` must name the
host's rank.

`--part routed --routes FILE` asks what limits the grouped `up` and `down`: both alone on served routes at 16 and 20 rows
(`--rows`), every layer in turn over synthetic weights that leave the cache. FILE is `probe-batch-ops.jsonl` of a
`batch-ops` run with one verify block per row count, whose `routes` records it takes. Arms: `kernel` (twice), the
controls `loads`, `incache`, `hollow`, `roof` and `roof-once` (table above), and `read-TxG`, a plain read of `roof`'s bytes
by G groups of T threads: the fastest is the bound. `unique_tb_s` counts each expert once, `loaded_tb_s` every pass over
it; for `incache` both are equivalents, no memory traffic. About 11 GB of weights and 65 s per row count.

- Every arm is first compared with products in f64 on the host. `accuracy` records hold the largest error and the
  pipelines that ran: read MLX's kernel there, since it depends on the matrix shape as well as on the rows.
- A call waits for the previous one through one small copy, whose own time (`link_us`) the
  `summary` rows subtract. `streaming` calls walk through distinct weights, `cached` ones repeat one; for the head and
  Engram `cached` takes the first 4,096 weight rows, so compare rates, not times. `one_pass_gb_s` counts the weights
  once, however often the kernel reads them.
- It cannot show an operator's cost in the block, the effect of real activations, or a kernel with the epilogue fused
  in (`native` runs packing, product and epilogue apart).

**Served runs of eight streams.**

- **Steady window:** the calls with all eight streams, from the one after the last stream's joining call to the end of
  the first stream. With `max_sequences = 8` nothing can prefill then; `batch-cycle-report.py` checks a traced run's
  calls against the engine's ticks.
- `run --fresh TAG` shifts the seeds and puts TAG in front of every prompt: text that no launch has generated before,
  so other Engram rows. A replayed text may find its rows in the page cache already: count them with
  `tools/engram-pages.py snap` before each launch.
- **The plain step on the wall clock.** `batch-cycle-report.py` knows a `--decode plain` launch by its ticks and needs
  `LEO_TIMELINE_PASSES=1`. A step is queued while the GPU runs the one before, so its period runs on the GPU, from the end of
  one step's pick to the end of the next one's. Every instant is in one bucket: work, a spin (for the peer at a TP sum, for a
  CPU task), or idle by its cause. Beside that: the client's stamps, the time between two steps, the parts of the step, the
  waits for the other Mac before and after its half was out, Engram, and whether the host was ever late. Steps in which a
  kernel ran for the first time, and those over 1.5 times the median, are left out of the means and listed.
- **Launches against each other.** `--versus` pairs plain and DSpark launches of one tag in their order in time; run a
  second tag in the opposite order. It also gives the time of a plain step and of a DSpark cycle at each N.
  `--cut TOKENS` ends each window when its first stream has that many tokens, for launches with different caps.
- A cycle is **slow** when it takes more than 1.5 times what its N lets expect; the records do not say why. The mix is
  given with and without them. *Steps in N* is a regression, tagged as inference.
- Only a run with the route log (`--verify-moe-trace`) says which drafts the 32-row cap cut.

### Prefill operator profile

Where a served prefill slice's GPU time goes, stage by stage. Measurement only. The prefill marks its stages as it builds
them (`leo_mlx::tap::stage`, one relaxed atomic load each when no probe is armed). `leo-rank probe prefill-ops` prefills
one record of a `tools/prefill-profile.py` workload again and again in one process, as served (chunks counted from a deep
hit included), with a fresh cache per pass, warm Engram pages and the decode probe's lead-in. A cached prefix is kept in
`--prefix-dir` (built when missing). Every pass also records MLX's live bytes before it and its peak.

```sh
LEO_TIMELINE=1 LEO_TIMELINE_PASSES=1 leoctl acquire --hosts all --timed exclusive --shm attach --timeout 1800 --duration 300 -- \
  leoctl run --label prefill-ops -- probe prefill-ops --workload "$W" --case "$ID" --prefix-dir "$DIR" \
    --arms R,R2,S --each gate_up,down,shared --pairs 3 --budget-s 220
tools/prefill-ops-report.py "$RUN_DIR"   # several launches of the same case and arms: several RUN_DIRs; --census, --json
```

| Arm | What runs | What the report takes from it |
|---|---|---|
| `R`, `R2` | production, traced and marked, twice | the reference and the A/A noise |
| `N` | production without marks or trace | what tracing costs |
| `S` | an encoder per stage | each stage's *shared* time: every instant divided among the encoders running then |
| `F` | every half-layer after all the GPU work before it | what the overlap that production keeps is worth: a half's work before its pre-norm (docs/design.md section 6, "The two prefill chunks in series on the GPU") |
| `X1`, `X2` | the stage `--known` issued once and twice more in every layer | a known cost: twice the addition must cost twice as much |
| `--each STAGE,…` (`+STAGE`) | that stage issued once more in every layer, behind a barrier | *addition*: what one more of it costs, per pass and per time |

- **`rope_attention`** is the tensor-unit attention, which rotates q, attends, rotates back and activates in one kernel.
  The other attention paths have a stage for each: `rope_q`, `attention` and `rope_out`.
- **`hc_turn`** is the kernel between two halves: the update of the streams with the last half's sum, and the next
  half's input mix and projection. The norm behind it then rounds its result, so `hc_norm` contains `act_x`. A half that
  starts without it has `hc_post` (unless it is a chunk's first), its projection in `hc_mixes`, and a stage `act_x`.
- **G**, the productive GPU time, is the union of the compute encoders without those that only spin on a fence; spin and
  idle are what is left of the pass. Command buffers are not used: they contain the waits for the rank sums.
- **Contrasts are of whole passes**, per block of a random round and its mirror. An interval needs six blocks; launches are
  pooled as blocks, never as times.
- **Shared time is not a cost.** It divides by count, not by use, so stages that run beside each other, as the shared
  expert beside the routed experts, get equal parts whatever they need. Use addition for those.
- **What an addition contains.** The repeat reads inputs that the first issue has just read and writes the same output
  again. A dispatch that writes into one of its inputs repeats into a scratch buffer, so its traffic differs. Scatters and
  dispatches that bind a raw buffer are not repeated; the report says how many of a stage's dispatches were.
- **Exposed waits** are named by the stage that ran next (`hc_turn` and `hc_post` add a rank sum), a proxy for what was
  waited for.
- `--census` lists production's dispatches and what every stage reads, writes and multiplies. Its bytes are whole arrays from
  the graph, not traffic.
- **Gates come first:** the trace is whole, every pass has the bits of production (residuals, draft taps, every cache slot; a
  difference stops the probe), every half has R's dispatches, all of them have a stage, and A/A, tracing, the split and the
  known cost stay inside their limits. A table under a failed gate is not evidence.
- A long run overflows the trace's default of 4 million rows and fails the first gate: set `LEO_TIMELINE_MAX_EVENTS`.

### Prefill operators alone

What one prefill operator, one intermediate or one dispatch costs with nothing beside it, and the read, write and multiply
rates to hold it against. Measurement only. `leo-rank probe prefill-alone` opens no transport, so under `leoctl run` both
Macs measure at once, each by itself. It needs 44 GB available, 20 of them its own.

```sh
leoctl acquire --hosts all --timed exclusive --shm attach --timeout 1800 --duration 300 -- \
  leoctl run --label alone -- probe prefill-alone --parts multiply,experts,index --routes "$DIR" --budget 90
tools/prefill-alone-report.py "$RUN_DIR/rank0/probe-prefill-alone.jsonl"
```

| `--parts` | What runs |
|---|---|
| `ladder` | empty dispatches at the grids of the prefill's own kernels, in chains: independent, behind a barrier, an encoder split or a commit; and a read of the kernel's bytes, whole and in dependent pieces |
| `transit` | a producer that stores X or only computes it, then a consumer that loads X or computes it, for the size of every intermediate of a chunk |
| `roofs` | plain reads of the experts' weights and reads, writes and copies of residual-sized arrays, by launch shape |
| `multiply` | the dense MXFP8 projections as served, and the same weights decoded once to bf16, with a byte comparison |
| `rates` | arithmetic ceilings: small products in bf16 on the tensor unit and in fp32 on SIMD groups, their operands in cache |
| `experts` | tile scan, gate and up, and down of the routed experts by row count, with a fit a + b · rows |
| `glue` | the operators between the large products |
| `index` | key unpacking, attention, index scoring and selection, by `--contexts` |

- **A time is the GPU time of one repetition's own compute encoder,** fenced behind the one before by a one-thread dispatch.
  It has no graph building, no overlap and no commit in it; in `ladder` it includes the gaps at the splits. The `null` case
  is what the encoder itself costs; it is not subtracted. The probe fails if encoders overlap or a repetition was split.
- **The GPU's clock follows its load.** So tensor products precede every evaluation, the next evaluation is queued before
  the last ends, and a fixed arithmetic workload runs before and after every repetition. The report drops a repetition when
  that workload is more than 5 % from its median, and says how many it dropped. The median is each part's own: compare it
  before comparing times between parts.
- **Real:** the kernels, their launches and the weights of `--layers`. **Random:** activations, index keys and attention
  selections. Routes come from `probe prefill --dump-routes` (the last rank writes them: copy them to the other Mac);
  without `--routes` they are random too. The records say which.
- An interval needs six blocks. Every part runs at least one, then as many as its share of `--budget` allows.

### Second TB5 link (en3)

2026-12-02, `rdma_en4` against `rdma_en4,rdma_en3`; `jaccl-bench` of 50 reps, TTFT in an A/B/A/B session on that day's
build:

| Measurement | one link | two links | Result |
|---|---:|---:|---|
| JACCL all_sum, 5 MiB p50 | 705 µs | 417 µs | 1.69× faster |
| JACCL all_sum, 10 MiB p50 | 1168 µs | 710 µs | 1.65× faster |
| JACCL all_sum, 20 MiB p50 | 2985 µs | 1328 µs | 2.25× faster |
| JACCL all_gather, 4 MiB/rank p50 | 735 µs | 397 µs | 1.85× faster |
| 16K TTFT, median (6 measured reps) | 6.256 s | 5.823 s | 6.9% faster |
| 128K TTFT, median (4 measured reps) | 47.837 s | 46.192 s | 3.4% faster |

Decode at a 128-token prompt showed no meaningful regression; outputs were identical across configurations and ranks.

### Prefill kernels (2026-12-02)

Two-Mac A/B sessions, d5 bench, each change alone against the build before it (docs/kernels.md has the kernels and their
one-Mac microbenchmarks); TTFT:

| Change | 2K | 16K | 128K | Bits |
|---|---|---|---|---|
| Indexer: NAX candidate scorer, `index_select`, `leo_fp4_act` | 898.2 → 885.6 ms (−1.4%) | 5835.7 → 5409.4 ms (−7.3%) | 46213.2 → 42538.9 ms (−8.0%) | equal |
| Routed experts on the tensor unit (`leo_mlx::moe_nax`) | 0.8977 → 0.8044 s (10.4% faster) | 5.6713 → 5.4509 s (3.9% faster) | 45.9716 → 44.1766 s (3.9% faster) | equal |

- `PrefillFfn::new` compiles the MoE plans at load: 1,389 ms (rank 0) and 1,021 ms (rank 1) at the first launch of a
  build, 5–8 ms at later ones (Metal's shader cache persists across processes).
- Tried and dropped: a fused Engram gate/residual (one Mac, `[1, 4096, 4, 5120]` 7.24 → 0.858 ms) changed bits: its f32
  sums run in another order than MLX's, 221 of 41,943,040 outputs differed at `[1, 2048, 4, 5120]`, and QET part A
  failed with it. `leo_engram_gate` (docs/kernels.md) keeps MLX's order and bits. A fused prefill `norm()` was 0.92× at
  D = 512 and 1.83× at D = 1280, and not byte-equal; the later `leo_prefill_norm` (docs/kernels.md) is.

### Pipelines at load (2026-12-24)

A server builds the pipelines of its prefills and decode calls before it takes requests (docs/kernels.md, "Pipelines
built at load"); the rank log has the parts in its line `prefill and decode pipelines built`.

**With the prefills.** Served, two Macs, 1214, default d5, no vision encoder, one launch each, ms (rank 0 / rank 1):

| | first launch of the build | second launch | decode's pipelines alone, second launch |
|---|---:|---:|---:|
| the calls' graphs, on the CPU | 878 / 931 | 911 / 950 | 491 / 497 |
| kernels, compiled by eight threads | 239 / 270 | 21 / 21 | 19 / 18 |
| the same kernels, then built by MLX | 77 / 82 | 75 / 78 | 68 / 68 |
| MLX's own operations | 305 / 356 | 307 / 359 | 128 / 143 |
| the step | 1,519 / 1,669 | 1,335 / 1,436 | 717 / 743 |

The kernels are 494 instead of 405. So the prefills add 0.6 to 0.7 s to a start, most of it graph building.

**What it saves** (the same launches, served one at a time, thinking on, T 1.0, top_p 0.95, Engram pages in memory; both
builds from before source layers unpacked their KV rows once a chunk; order old, new, new, old; mean paired difference and
its 95 % interval, the slower rank's prefill time):

| cold prompts | pairs | old, ms | new - old, ms | first token, new - old, ms |
|---|---:|---:|---:|---:|
| 4,530 to 8,009 rows, lengths that no launch had used | 16 | 1,739 | -61.8 ± 10.3 | -62.6 ± 15.4 |
| 8,192 rows | 8 | 2,017 | -6.6 ± 12.1 | -12.1 ± 18.2 |
| 512 rows | 8 | 260 | -3.0 ± 2.5 | -4.5 ± 4.0 |

- The two old launches differ: -73 ms at the new lengths against the first, -51 against the second.
- The system's shader cache keeps a variant across launches of a build: four lengths of the first old launch took
  59 ± 28 ms less in the last one, and still 20 ± 21 ms more than in the new build.
- Of 3,863 requests in a log of four days, the last chunk had 2,497 different lengths. So 65 % of them would have
  compiled in a server that never restarts, and 81 % in one that starts anew each day.

One Mac (host-a, 2026-12-24, reduced model, dev build, filled shader cache), one load step each, ms:

| | plain, decode alone | plain | speculative |
|---|---:|---:|---:|
| the calls' graphs, on the CPU | 118 | 648 | 989 |
| kernels, compiled by eight threads, then built by MLX | 105 | 50 | 64 |
| MLX's own operations | 71 | 212 | 238 |
| kernels / operations | 146 / 595 | 241 / 1,793 | 486 / 3,839 |

The first column is a load step with the prefills left out, on host-b; the others are the first of each kind in
`served::tests::load_cost`. The prefills add some 0.6 to 0.7 s here, most of it graphs of 40 layers for each of 45
forms. All 486 kernels under names no cache holds: 27.5 s in MLX alone, 14.3 s with 2 threads ahead of it, 7.8 s with 4
and 4.1 s with 8. The load holds at most 1.4 GB over the model while it runs.

Before, a chunk of a length that the process had not seen compiled five kernels. In a test on one Mac each took 32 to
56 ms: 245 ms for a cold prompt of 1,837 tokens, 224 for 611 more after 4,096 (host-b, one run, kernels the system had not
cached). The served prompts above lost less; why was not examined.

**The decode calls alone,** before the prefills joined them. Served, two Macs, 1214, default d5, one launch each, ms
(rank 0 / rank 1):

| | first launch of a build | second launch |
|---|---:|---:|
| the calls' graphs, on the CPU | 483 / 530 | 501 / 559 |
| kernels, compiled by eight threads | 358 / 452 | 17 / 17 |
| the same kernels, then built by MLX | 69 / 73 | 69 / 68 |
| MLX's own operations | 133 / 209 | 125 / 140 |
| the step | 1,060 / 1,280 | 720 / 800 |

At the first launch the system's shader cache already held part of the kernels, at the second all. Launch to ready was
7.09 s before this change (03:12 UTC) and 7.08 s with it (13:00 UTC): single launches of different mains, both with a
filled cache and the vision encoder. In 394 served cycles after the first launch no decode call compiled a kernel.

- **Nothing cached:** the check-long test `served::tests::load_cost` (one Mac at a time, reduced model, opt-level 3)
  compiles all 401 kernels under names no cache holds: 20.1 s in MLX alone, 10.5 s with 2 threads ahead of it, 5.5 s
  with 4 and 3.0 s with 8, which the server takes (host-a; host-b 23.0, 12.8, 6.3 and 3.8 s). That is the compile alone:
  such a step takes about 0.6 s more. What MLX's own pipelines cost without a cache was not measured.
- **Plain only** (`--decode plain`, 144 kernels), same test, filled cache: 0.16 s on host-a and 0.18 s on host-b.
- **Memory,** same test: at most 0.75 GB over the model while it runs, for the zeros of the longest context; freed at its
  end.
- Before, a first decode call with a new row count compiled 7 to 11 kernels in the call, some 30 ms each when the system
  had not cached them.

### Prefill attention half in fewer passes (2026-12-23)

`leo_prefill_attention`, `leo_prefill_round` and `leo_prefill_norm` (docs/kernels.md) against the kernels they replace. Two
Macs, unthrottled, resident 1214, `probe prefill-ops`: both sets in one process, whole passes, warm Engram pages, six
blocks a case. Every pass had equal bits. GPU time (G) on rank 0; rank 1's differences are within 2 ms of these:

| case | before | after | difference |
|---|---:|---:|---:|
| 8K cold | 2,115 ms | 2,042 ms | −73 ± 7 ms |
| 8K on a 129,024-token context | 2,612 ms | 2,544 ms | −68 ± 3 ms |

- **Wall time:** −100 ± 7 ms on the long context, but only −13 ± 8 ms cold, over five blocks: the first one is left out for
  the stall below, and with it the cold case is unresolved. There the wait for the MoE's rank sum grows from 23 to 88 ms.
  The likely reason is that the other chunk's attention half, now shorter, no longer covers it.
- **The stall** was about 0.8 s in the first cold pass with the new kernels, and gone at the next launch: Metal compiles a
  pipeline at its first use. It was measured without the warm-up. The kernels are now compiled at load
  (`PrefillAttn::warm`); what that adds to a load was not measured.

### Short-prefill NAX (2026-12-07)

Sorted prefill chunks run the routed MoE on NAX from 32 rows (native blocks before, below 171 rows at top-6). Only
32–170-row chunks changed bits, including long-prompt tails and suffixes after prefix restore. docs/kernels.md,
"Short-prefill measurements", has the probe table (41–105 ms saved at 32–170 rows) and the exactness gate; its pooled
symmetric ΔNLL was +0.000181 nats/token [−0.000620, +0.000983] over 76 prompts (HumanEval +0.000750 [−0.000302,
+0.001850], MBPP −0.000531 [−0.001703, +0.000618]; gate ±0.005), the ranks bit-identical. Served, one A/B session
without a second A arm: code at one stream went from 464.67 to 173.26 ms TTFT p50; the other cells are within session
drift or cannot be attributed.

### Tensor-unit attention on layers 0–1 and a shorter pipeline lag

Two prefill changes of 2026-12-02 (d5 bench, two links):

- **Layers 0–1 on the tensor unit:** the window-only layers run `omlx_dsv4_sparse_attention_nax` with K = 0
  (docs/kernels.md, "Prefill window-only attention on the tensor unit"). Not bit-equal to stock (fp16 instead of bf16
  softmax weights, not lower precision); a design decision, docs/design.md section 5.
- **Pipeline lag 1** (`prefill::pipeline::LAG`): the younger chunk trails the older by one layer, not by the reference
  runtime's 20. Bit-exact: same chunk grid, kernels and per-chunk inputs, only the interleaving changes.

One session, order main, lag 2, lag 1, lag 1, lag 2, main; TTFT in s, median of every timed run (2K, 8K and 16K: 3 per
round, two rounds, lag 1 at 2K one round; 128K: 2 runs, one round):

| prompt | before | NAX + lag 2 | NAX + lag 1 (shipped) | shipped vs before |
|---|---:|---:|---:|---:|
| 2K | 0.898 | 0.843 | 0.843 | −6.2 % |
| 8K | 3.023 | 2.598 | 2.553 | −15.5 % |
| 16K | 5.823 | 5.079 | 5.041 | −13.4 % |
| 128K | 46.217 | 42.272 | 42.305 | −8.5 % |

- **The lag measurement.** Lag 1 beats lag 2 beyond the within-round spread in both rounds at 8K (−0.037 / −0.047 s) and
  16K (−0.030 / −0.048 s); at 128K the two are within the 0.37 s spread. The lag alone, on the build before, from 20 to
  2 / 1: 8K 3.032 → 2.809 s (lag 2), 16K 5.825 → 5.596 / 5.508 s, 128K 46.288 → 45.970 / 45.859 s, with every compared
  output byte-identical.
- **Exactness of the tensor-unit attention.** It changes the prefill bits from layer 1 on: 53 of 280 cache slots per
  primer prompt, up to rel L2 0.67. On a natural 16K prompt the first token's logprob moves −1.6837 → −1.5938 and greedy
  tokens diverge after 3 of 16. Teacher-forced ΔNLL (16 texts, 2048 context + 512 forced tokens, plain decode after each
  build's own prefill, 95 % paired bootstrap over the 8,192 tokens, 10k resamples) is −0.0128 nats/token [−0.0219,
  −0.0040], informational, not a gate. Rank 0 equalled rank 1 in every run.

## 6. Serving

```sh
leoctl serve [--label L] [--grace S] [--no-preempt]  # cooperative, foreground; default grace 30 s
leoctl serve [--label L] -- --decode plain  # plain greedy decode (no draft loaded); `-- --decode d1`: DSpark d1
leoctl serve [--label L] -- --no-vision  # text only: no vision encoder, reserve or weight load (1214 serves images by default)
leoctl stop --service        # stop only the cooperative service from another shell (or Ctrl-C in its own)
```

Image input is on by default when the launch serves the pinned 1214 checkpoint (rank 0 loads the vision encoder from
leo.toml's `hf_snapshot`; the 1017 model directory and legacy file-mode directories stay text only). See
[Vision serving](vision-serving.md) for `--no-vision`, the `--vision-weights` override, supported request formats and
limits, and the functional smoke client; its "Acceptance (2026-12-21)" section has the two-host acceptance results
(QET on 1017, the encoder oracle, KV reuse and replay, limits and memory, the text-only A/B).

Vision costs rank 0 a reserve of about 6.07 GiB and loads and hashes 0.97 GB of weights before HTTP binds, so
`x-leo-max-prompt-tokens` is lower: measured 2026-12-21, plain decode, 596,518 with vision against 890,531 without. A
text benchmark that must be comparable with results recorded before vision was the default passes `--no-vision`
(the session scripts in `tools/` do, through `tools/text-only-args.sh`, which omits it for a build that predates the
flag).

`leoctl serve` needs a committed lease epoch. With none it refuses (exit 75), names the commands that begin one and
starts nothing (docs/leases.md section 7). It has a cooperative and an exclusive form; docs/leases.md section
13.7 has their admission, exit codes and races.

`tools/batching-session.sh`, `concurrency-session.sh`, `mem-session.sh`, `power-sweep.sh`, `prefix-cache-sweep.sh` and
`prefix-subblock-sweep.sh` run under `leoctl acquire --hosts all --timed exclusive --shm attach`, with the weights held
before (`leoctl hold`, outside the acquire). They check that lease first (`tools/session-lease.sh`: `leoctl lease verify
--json`, kept as `lease*.jsonl` in the session dir; `leoctl segment` is refused under a lease) and exit 2 before they
change anything without it. Under it a session may sync as often as it needs, also after a config edit and also another
build: the segment's key comes from the checkpoint's provenance, not from the build, so every build with the same
conversion version attaches to the same resident generation. An A/B baseline must itself know leases; the A/B sessions
check that before the first sync.

**Cooperative** (plain `leoctl serve`, outside any lease). A foreground supervisor on the lock host keeps a server up. It
holds a lease of every host attached to the resident segment (timed none), and under it starts both ranks and an
internal SSH forward. It owns a front at `127.0.0.1:18080` for its whole life and logs
`ready http://127.0.0.1:18080/v1`. `leoctl serve --json`
also emits a `ready` event with the public URL, mode and decode on stdout (section 11). The supervisor's child logs
`[launch] ready <internal URL>` on stderr; clients must use the supervisor's event, not the internal URL. Arguments
after `--` go to both ranks. `--grace S` sets the drain period (default 30 seconds); `--no-preempt` makes the
service non-preemptible. These options are for cooperative mode only. The supervisor supplies `--drain-grace`
to both ranks; do not pass that rank flag yourself in cooperative mode.

**The weight hold.** Before every launch the supervisor looks for the segment the lock host advertises:
- resident: it attaches to that generation. A segment of another model dir is refused by the ranks (exit 7, naming
  `leoctl hold --replace`);
- none, with a fill running or queued (someone's `leoctl hold`): it waits for it;
- none otherwise: it starts `leoctl hold --ttl <[hold] serve_ttl_s> --timeout 600` (the recorded leoctl) and waits. The
  fill queues for its own lease, so it waits for running leases and checks. Its output:
  `<state>/runs/<stamp>-<label>-hold/hold.{out,err}` (and the hold's own run dir). A hold that fails is retried
  after a backoff (10 s doubling, at most 300 s), for ever.

That hold runs detached: in its own session (no terminal signal or group stop signal), an empty signal mask, no
inherited file descriptor beyond 0-2 and no `LEO_TIMED_LOCK`/`LEO_GPU_LOCK`. It outlives the service: a stop, a yield
or a crash leaves it, also while it still fills, and the next `serve` attaches without refilling. To release it, stop
the service with `leoctl stop --service`, then `leoctl request-release` (otherwise the service refills it). When a
segment ends under the service (TTL, release, replacement or a crash, whoever started it), the attached ranks exit
and the supervisor attaches to the next generation or starts a hold, without a manual restart (section 4).

**Yield.** Any lease request in the queue, such as a timed `acquire`, makes a preemptible service yield: the front stops
forwarding new connections, accepted requests may finish during the grace, and remaining streams receive an error
event followed by `[DONE]`. Once no rank is left on either Mac the supervisor drops its lease. It relaunches by itself
when no conflicting lease is held or queued. A `--no-preempt` service never yields.

While it is not serving, the front returns HTTP 503, `Retry-After` and an OpenAI-shaped error, and closes the
connection. `Retry-After` runs to the earliest known end of the leases it waits for, to the next try, or to 10 seconds
past the start of a relaunch; it is 30 seconds when nothing is known. Existing keep-alive connections already forwarded
to the ranks cannot be switched to 503; reconnect after a disconnect.

**Crashes.** A first launch that ends before `ready` ends the supervisor with its exit code (`failed`). Later, a
launch that ends is retried for ever: 10 s after one that was ready, else after a backoff of 10 s doubling per
launch in a row that ended before `ready`, at most 300 s. The supervisor never stays in `restarting` without a
next try.

The service's lease holds the GPU test lock but not the timed-run lock: checks run beside it, so serving speed is
best-effort. Unleased GPU tests wait until the service yields or stops; only a queued lease request (including a
focused run) can make a cooperative service yield. The 24 GB launch preflight is checked on each launch, not
continuously.

**State.** `leoctl status` shows the service's state, lease and segment generation, preemptibility, endpoint, supervisor
pid, launch and preemption counts, current run dir and, while it is down and waiting, why (`reason`).
`<state>/service.json` records the same; state changes and each new reason go to
`<state>/runs/<stamp>-<label>-service/events.jsonl`. The reasons:
- `launch N exited C; next try in S s` (a launch that was ready ended);
- `launch N ended before ready (exit C), K in a row; next try in S s`;
- `waiting: no segment resident, starting hold`;
- `waiting: no segment resident; the weight hold (pid P) is filling (S s)` (its own hold, also while that is queued);
- `waiting: no segment resident; a segment fill is under way` or `... is queued` (another hold);
- `waiting: no segment resident; the weight hold failed (exit C): <its message>; next try in S s`;
- `waiting: for its turn in the lease queue`;
- `waiting: the lease is held or wanted by: <purpose> (pid P), queued request N, ...`;
- `waiting: yielded to <the same list>`;
- `waiting: not admitted: <why>; next try in S s`, or `waiting: <why host-a's anchor failed>; next try in S s`;
- `waiting: ... does not read (...)`: the segment advertisement or the lease state cannot be read.

**Exclusive**, for measurements: `leoctl acquire --hosts all --shm attach --timeout S --duration S -- leoctl serve`. The
lease must attach to a resident segment (exit 4 otherwise, naming `leoctl hold`); this form never starts a hold. It
serves through a direct SSH forward on the same port until a signal, `leoctl stop` inside the lease, a rank exit or
the lease's `--duration`.

A measurement session that needs port 18080 has to stop the cooperative supervisor once `acquire` has drained it (its
front holds the port while it lives) and start the service again with plain `leoctl serve` after the lease.

Decode modes (`leo-rank --decode`, default `d5`): every request uses DSpark d5 (docs/dspark.md §5, §11);
`--decode plain` selects plain decode and `--decode d<K>` selects DSpark. Greedy d1 is token-identical to plain greedy.
Sampled requests (`temperature` > 0, including thinking) use speculative sampling in the DSpark modes; plain sampled
decode runs on the GPU through greedy's lookahead pipeline. A seed reproduces within one decode mode, not across modes.
Rank logs show `decoding decode=leo@d5` (or `leo`, `leo@d<K>`) and `DSpark draft loaded` when the draft is loaded;
`init.json`'s `dspark_block_size` is null without the draft. Under DSpark a cycle emits up to 6 tokens; the server
streams them back to back, one SSE event per token. A cancel lands at the next cycle boundary. Measured speeds: section
8.

Endpoints (OpenAI-compatible): `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`, streamed
(SSE, `stream: true`, `stream_options.include_usage`) and not. `/v1/models` lists `deepseek-v4.1-flash` with
`input_modalities`: `["text"]`, or `["text", "image"]` when rank 0 serves with vision on, the default for 1214 (docs/vision-serving.md).

Supported parameters and limits (both endpoints):
- `temperature` defaults to **1.0**: send `"temperature": 0` for greedy. `top_p`, `seed`; `top_k` is not supported.
- `logprobs`: reported values are `logit − logsumexp(logits)` from the raw model logits, not the sampling
  distribution. `[serve] max_top_logprobs` caps the number of requested alternatives (default 20, configurable
  from 1 to 256). Above the cap gives HTTP **400** (`invalid_request_error`). The same logprobs are available
  in streaming and non-streaming responses.
- `priority` (integer, default 0, 32-bit; vLLM's meaning: a lower value is served earlier). Waiting requests are
  admitted by priority, FIFO within one. A **negative** priority also takes a priority slot when all
  `max_sequences` places are taken (below), and its prefill slices and decode steps run ahead of every other
  request's work. A non-integer value, or one outside the 32-bit range, gives HTTP **400** (`invalid_request_error`). The value is recorded in the request's row
  (`requests.priority`) and its `engine` span.
- `stop`: up to 4 non-empty strings; `n` = 1 only. No `ignore_eos`: generation ends at EOS.
- Several requests run at once, up to leo.toml's `[serve] max_sequences` (default 4), interleaved per decode step,
  DSpark cycle or prefill pass. DSpark requests share batched cycles from `[serve] dspark_batch_from`
  on (default 2); plain ones share batched plain steps from two on.
  Co-arriving eligible prompt tails share a prefill pass from `[serve] prefill_batch_from` on (default 2).
  Other requests queue FIFO ("Several requests in flight" below). One request alone is unchanged; rounding under
  load is described there too. A disconnect cancels only its request.

`/v1/completions` (raw text, no chat format):
- `prompt`: a string or exact token ids (`[ids]`). The string is encoded with Leo's tokenizer as is, so a
  special-token spelling in it (`<｜User｜>`) becomes that special token: intended, a raw prompt is the caller's
  own template. Chat does not do this (below).
- `max_tokens` (or `max_completion_tokens`) defaults to 4096 (`serve.rs` `DEFAULT_MAX_TOKENS`).
- `logprobs: n` (0 through the cap): omit to disable reporting. For `0` and `1`, each `top_logprobs` map holds
  just the generated token. For `n > 1`, it holds the top `n` alternatives keyed by token text, plus the
  generated token if outside the top `n`. The sampled value also appears in `token_logprobs`.
- `stop` strings match the raw output text; the text before the first match is returned and the request is cancelled.

`/v1/chat/completions` goes through DeepSeek's official deepseek-recipe 0.2.0 (request conversion, the V4.1
prompt, output parsing; leo-rank `chat.rs`, rank 0 only; rank 1 gets token ids, sampling values and any projected image rows):
- `model`: `deepseek-v4.1-flash` or the checkpoint's name `DeepSeek-V4.1-Flash`; omitted means the served model.
  Any other name gets **404** (`invalid_request_error`, `param: "model"`, `code: "model_not_found"`).
- Messages: `system`, `user`, `assistant` (with `tool_calls`, and `prefix: true` to continue it), `tool`
  (`tool_call_id`). Text content parts are accepted. Image parts get a 400 with `--no-vision` or on a model directory without vision; see [Vision serving](vision-serving.md).
  A special-token spelling typed in message text stays plain text (no turn injection).
- **Thinking.** Default: plain chat (non-thinking). `thinking: {"type": "enabled" | "adaptive" | "disabled"}`
  decides first; otherwise `reasoning_effort` `"none"` is plain chat and any other value turns thinking on
  (`minimal`/`low` → low, `medium`/`high` → high, `xhigh`, `ultra`/`max` → max; thinking without an effort is high).
  Thinking mode **forces `temperature` 1.0 and `top_p` ≥ 0.95** (the recipe's rule), so thinking requests are
  sampled; in the `d<K>` modes they decode with speculative sampling. The answer carries `message.reasoning_content`
  (streamed: `delta.reasoning_content` chunks before the content chunks).
- **Tools.** `tools` and `tool_choice` are rendered into the prompt. A tool call comes back in OpenAI format:
  `message.tool_calls[{id: "call_…", type: "function", function: {name, arguments}}]` (`arguments` a JSON
  string; `content` null when there is none) and `finish_reason: "tool_calls"`. Streamed: one chunk
  `delta.tool_calls[{index, id, type, function: {name, arguments: ""}}]` per call, then
  `delta.tool_calls[{index, function: {arguments}}]` pieces. Send the result back as a `tool` message with the
  call's `id` as `tool_call_id`. Leo mints the ids.
  The recipe's parser is lenient: a malformed tool call can come back with `finish_reason: "tool_calls"` and
  `arguments` that are not valid JSON, and the called names are not checked against the declared `tools`. Validate
  both before running a call. Output the recipe cannot parse never fails the request: it returns what was parsed.
- **`stop`** strings are the recipe's: they match in the answer content only, not in reasoning or tool-call
  markup. A match ends the output (`finish_reason: "stop"`) and cancels the request.
- **`max_tokens`** (or `max_completion_tokens`): unset, the recipe's default: 8192 plain, 65536 thinking, 131072
  thinking at effort max, lowered to the context left after the prompt; above 393216 is a 400.
- **Context limit:** `text_config.max_position_embeddings` from the checkpoint's `config.json` (1,048,576; read on
  rank 0 at launch). A prompt plus `max_tokens` beyond it gets **400** (`code: "context_length_exceeded"`), checked
  before the memory guard's 413 below. The guard is the tighter bound in practice, and decode (plain or DSpark) past
  262,144 index keys is outside what Leo was verified for (docs/design.md section 1; DSpark: docs/dspark.md section 6), except
  that facts planted in prompts of up to 1M tokens were found (section 8, "Prompts up to 1M tokens").
- `usage.completion_tokens_details.reasoning_tokens` (thinking mode only): tokens of the reasoning content.
  `completion_tokens` counts every generated token (markup included).
- `usage.prompt_tokens_details.cached_tokens` (both endpoints, always present): prompt tokens restored from the
  prefix cache ("Prefix cache" below); 0 on a miss.
- `logprobs`: each token's logprob is reported once, with the text it produced (never ahead of it):
  `logprobs.content` for answer tokens, `logprobs.reasoning_content` for reasoning tokens (thinking mode; streamed
  reasoning chunks carry `{"content": null, "reasoning_content": [...]}`). Markup tokens (`</think>`, tool-call
  syntax) and tokens whose text is only partly returned (cut by a stop string, or by markup such as the `\n\n`
  before a tool call) are not reported.
  With `logprobs: true`, `top_logprobs: 0` returns the generated token's logprob with no alternatives. With
  `top_logprobs: 1` (or omitted), the sole entry is the generated token, as before. With `top_logprobs > 1`,
  the list contains the highest-probability alternatives in descending order, each with `token`, `logprob`
  and `bytes`. The generated token's own entry is always reported separately, even when it is not in that list.
- **`response_format`** (`json_schema`): the schema is rendered into the prompt as the recipe does. It is **not
  enforced**: Leo has no constrained decoding, so the output may not match it. `regex` formats are not rendered.
- Plain chat (no thinking, no tools) gives the same full bodies as the chat path before deepseek-recipe (`message.content`,
  `logprobs.content`, `usage` without details); streamed, the same text and logprobs, in the parser's chunks.

Both endpoints, continued:
- A request body has at most 8,454,144 bytes, enough for 1M tokens of text or ids, and 2 MiB with images; a longer one is a 413
  (`param: "body"`). Bodies over 2 MiB are taken one at a time (section 8, "Prompts up to 1M tokens").
- A request that does not fit in memory even alone first waits for memory, for up to leo.toml's `[memory] wait_s`
  (default 60 s; section 8, "When memory is short"). **The HTTP status stays open meanwhile,** streamed or not: the
  client gets neither headers nor keep-alives. A client with a time limit below `wait_s` gives up first. A disconnect
  ends the wait at once.
- After the wait it is refused with HTTP **413** (`invalid_request_error`, `param: "prompt"` when the prompt cannot fit
  even without output), or at once when waiting cannot help (a request with a negative `priority` is not refused: it
  waits, see "Several requests in flight"). The text says which it was and how long the request waited. The prefill
  scratch estimate includes uncached rows and any prefix replay.
  The response gives the cold prompt-only limit (priced at the cache limit of the ladder that fits most, section 8),
  which does not depend on a hit surviving a shorter prompt.
  Try again later if memory frees, or shorten the prompt. Rank 0 uses the lower of the two Macs' normalized
  available-memory samples. The first sample is taken after loading, then refreshed about once a
  second when no sequences are running or being admitted, even when the limit starts at zero. Rank 0 keeps
  the last budget if rank 1's TCP report is missing after two seconds. The limit stays steady while busy;
  external memory pressure is picked up at an idle boundary, not by cancelling active requests. Section 8
  gives the sample and guard math.
- `GET /v1/models` includes `X-Leo-Max-Prompt-Tokens` when the guard is active. `leoctl status` reads it from
  the current ready backend, in either serving mode. This is the longest uncached text prompt that memory allows without output,
  at most the model's context, and not a promise for any particular `max_tokens`. A known zero means
  not even a short cold prompt fits at the smallest cache limit; a missing header or unavailable backend gives no limit, not zero.
- `--mem-trace` (serving after `--`, and `bench`): every prefill prints one stderr line per half-layer in the rank log,
  `mem-trace t_ms=<unix ms> chunk=<c> half=<h> active=<B> cache=<B> peak=<B> avail=<B>` (MLX's live bytes, its buffer
  cache, the largest live bytes since the previous line, and the system's available bytes as the guard counts them).
  `tools/mem-sample.py` samples each Mac's available memory and its components (free, speculative, purgeable, reusable,
  inactive, active, file-backed, anonymous, compressed), wired and IOGPU memory with the same unix-ms stamps; with
  `--fast MS` also the two sums behind the prices of deep hits, every MS milliseconds.
  `tools/mem-session.sh` runs the served prefill-peak sessions (one `leoctl acquire`), `tools/mem-client.py` sends
  their natural-text requests and `tools/mem-report.py` tabulates the memory each request consumed.
- `--verify-moe-trace` (serving after `--`, DSpark `d<K>` only): each rank writes `<run>/rank<r>/verify-moe.jsonl`,
  one line per DSpark target-verify block with its streams (request id, cycle ordinal, verified width, accepted and
  emitted tokens) and every layer's routed experts accounted as logical weight passes and bytes of that rank (rows and
  tiles one pass per route, the grouped path one per 2 (up) / 4 (down) routes of an expert; the path `grouped-native`,
  the shared expert on the tensor unit, reads that one once per block), plus header, call and
  summary lines. Measurement only: the routes are read after the cycle's own host read, so the outputs are unchanged;
  writes go through a bounded queue (drops counted) up to 1 GiB per rank. Off, serving only checks the flag.
- Chat re-encodes the content. For token sequences that do not round-trip, send ids to `/v1/completions`.
- Possible follow-ups, not served: the Responses API (`/v1/responses`) and Anthropic's Messages API
  (`/v1/messages`); deepseek-recipe 0.2.0 has request converters for both.

**Several requests in flight.** Rank 0's engine interleaves the running requests tick by tick and batches their decode
steps, DSpark cycles and prompt tails. docs/design.md section 4 has the scheduling rules ("Several requests in flight",
"Batched decode", "Batched DSpark", "Batched prefill"); this is what an operator sets and sees.

The keys are optional ones of leo.toml's `[serve]`, used by rank 0 only. Edit the config on the lock host, then `leoctl
sync` (inside your `acquire`):

| Key | Default | Meaning |
|---|---|---|
| `max_sequences` | 4 (at least 1; 0 fails the launch) | requests running at once; the rest queue by `priority`, FIFO within one |
| `priority_slots` | 1 (0 allowed) | places beyond `max_sequences` for requests with a negative `priority` |
| `dspark_batch_from` | 2 (below 2 fails the launch) | from this many DSpark (or not yet started) requests on they share batched cycles; above `max_sequences + priority_slots`: they always take turns |
| `prefill_batch_from` | 2 (at least 2) | the fewest eligible prompt tails that share a prefill pass; above `max_sequences + priority_slots`: off |
| `prefill_batch_rows` | 4096 (1–4096) | cap on a pass's total rows |

The server's memory floor has its own table, read by both ranks: `[memory] floor_gb`, in whole GB from 8 to 64, default
16. Another value, or a different one on each host, fails the launch. Both ranks log it at start as `memory floor`
(`floor_bytes`). Section 8, "The floor", says what a lower one means. The table's other key is rank 0's alone: `wait_s`,
the whole seconds from 0 to 600 that a request waits for memory before it is refused, default 60; 0 refuses it at once
(section 8, "When memory is short").

Plain requests (every request under `--decode plain`) need no key: they share batched plain steps from two on. At most 8
requests share a step or cycle. The defaults are measured (section 8, "Batched DSpark serving" and "Batched prefill
serving"); nine or more streams are not.

- **Refusals.** A request that does not fit in memory even alone waits for memory, and the requests behind it pass it.
  It gets HTTP **413** when its time is up, or at once when it can never fit: `param: "prompt"` if the prompt cannot fit
  even without output, otherwise `param: "max_tokens"` with the largest accepted output cap. One that fits alone but not
  beside those that run waits at the head of the queue, and the requests behind it wait for it: long prompts or large
  `max_tokens` run fewer at once. So does a request that comes back from its prefix restore with fewer tokens than planned and
  no longer fits beside the others: it goes back to the head of the queue, before those that arrived after it. (Since 2026-12-25;
  it failed with an error before.) One with images keeps its image rows, and its place among the four for image files, while it
  waits. An idle refresh can lower the budget after the HTTP check. A queued head that then
  does not fit even alone waits for memory too; its status is 200 already, so when its time is up it fails with an
  error.
- **Negative `priority`.** Such a request is never refused for memory: it waits at the head of the queue, blocking the
  requests behind it, until it fits, is cancelled or its client disconnects. While it runs the others' work waits, so a
  long output stalls them for its whole run: use it for short requests (a classifier's `max_tokens: 1`).
- **Prefill beside decode.** Decoding streams wait while a prefill slice (one 4096-token chunk, up to 4 for a request
  alone) or a batched pass runs.
- **Ends are per request:** EOS, stop ids, `max_tokens`, a stop string, a disconnect or a cancel ends that request only.
  A drain (SIGUSR1) stops acceptance, lets running and queued requests finish within `--drain-grace`, then cancels each
  one still open.
- **Prefix cache:** two requests sharing a prefix that run at once both miss on it (each one's plan is made when it
  joins, before the other's insert); a later request hits.
- **Power target** (section 12): engine-wide, taken at each admission; it applies to every running request alike and
  turns batched prefill off.
- **Exactness:** a request whose decode runs alone is bit-identical to served alone, unless a batched prefill changed
  its tail's routed-expert path (co-arriving tails under 32 rows can: first-token logits and DSpark taps change). A
  batched row is exact up to rounding, so a greedy request's tokens can differ from bench's under load. The two ranks
  stay bit-identical. docs/design.md section 5, "Serving", has the measured bounds.
- **Logs.** Rank 0 logs the keys and limits at launch: `admission` (`max_sequences`, `priority_slots`,
  `dspark_batch_from`, `prefill_batch_from`, `prefill_batch_rows`, `max_batch`, `max_spec_batch`, `max_prefill_batch`,
  `kv_per_token`, `context_tokens`) and `rank 0 engine running`. Each rank logs `sequence ended` per request: id,
  tokens, digest, mode `plain` or `dspark`, `batched_steps` and `max_b` (batched plain steps and the largest batch),
  `cycles` (DSpark cycles, its starting one included), `batched_cycles` and `max_spec_b` (batched DSpark cycles and the
  largest group), reason. The line of one id must be equal in both ranks' logs (`<run dir>/rank0/log`, `rank1/log`); the
  engine also fails the tick after a difference ("desync at tick t"). The per-request `dspark_request` line
  (docs/dspark.md section 11) carries the same `id`.
- **Metrics:** `leo.requests.concurrency` is the set's size (running and prefilling sequences, itself included) when the
  request joined (1: it started alone; 0: it never joined), not the decode concurrency it ran under: that is in
  `leo.stream_segments` and the request's `streams_mean` / `streams_min` / `streams_max` (section 10). `queue_ms` is its
  wait in the queue, `memory_wait_ms` the part of it spent waiting for memory. TTFT and tok/s are per stream: a stream's
  decode time includes the other requests' ticks. Batched
  prefill parts have no `leo.prefill_chunks` row; with `LEO_TIMELINE=1` look for `serve_prefill_batch` (part count and
  total rows), `serve_apply_prefill_batch` (part count and gap), and each part's `serve_prefill_slice` (row count and
  start context).

```sh
curl -s localhost:18080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","temperature":0,"max_tokens":64,
       "messages":[{"role":"user","content":"Hello"}]}'
curl -sN localhost:18080/v1/completions -H 'content-type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","temperature":0,"max_tokens":64,"prompt":"Hello","stream":true,
       "logprobs":1,"stream_options":{"include_usage":true}}'
# thinking (sampled at temperature 1.0 whatever is sent)
curl -s localhost:18080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","reasoning_effort":"high","max_tokens":2048,
       "messages":[{"role":"user","content":"What is 17*23?"}]}'
# a tool call; answer it with {"role":"tool","tool_call_id":<the call's id>,"content":"..."} appended to the
# messages after the assistant message that holds the call
curl -s localhost:18080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","temperature":0,
       "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
                 "properties":{"city":{"type":"string"}},"required":["city"]}}}],
       "messages":[{"role":"user","content":"What is the weather in Seoul?"}]}'
```

### Prefix cache

Every rank keeps a checkpointed prefix cache. If an earlier request prefilled the same prefix, a later request
can restore the global rows and replay only the tail of that prefix. The cache is on by default; two flags
after `--`, the same on both ranks:

```sh
leoctl serve -- --prefix-mem-gib 4 --prefix-ssd-gib 64   # the defaults, GiB per rank
leoctl serve -- --prefix-mem-gib 0                       # SSD tier only; --prefix-ssd-gib 0: memory only
leoctl serve -- --prefix-mem-gib 0 --prefix-ssd-gib 0    # no prefix cache (no capture either)
leoctl serve -- --prefix-dir /tmp/leo-kv-test             # an isolated cache dir (absolute, on both hosts)
```

- **Global-only segments with SWA Bounded Replay.** A segment is a full 4096-token block, on the prefill's chunk grid,
  or the one tail of a request (a multiple of the 128-token unit, under 4096), storing only the KV-source layers'
  compressed global KV and index rows (3,645,440 bytes per full block per rank, ≈ 890 B/token); SWA windows, compressor
  pending slots, and Engram history are omitted. Prefill records completed block ranges with zero array copies, and
  end-of-request insertion serializes those ranges and the tail directly from the live cache. Rows are causal, so a
  segment also serves every shorter shared prefix: it carries a checkpoint key every 128 tokens, stored under its last
  one and found through the others (aliases kept in the file header and an in-memory index). A hit at position `P` is
  any multiple of 128 from 128 (`MIN_HIT`) up to `floor(ctx.len() / 128) * 128`, on the grid or not, including
  full-context hits; the engine replays the trailing 128 cached tokens `[P - 128, P)` before the first suffix slice,
  on the absolute chunk grid. The replay rebuilds SWA KV, mapped Engram history and DSpark taps without rewriting
  restored global KV/index rows (docs/dspark.md, "Prefix-cache hits"). It implements the model report's prefix-hit
  rule, not bit equality with a cold prefill; both ranks are still bit-identical. Cold requests, B = 1
  without hits, the regression gate, and served-vs-bench equality without hits keep their exactness contract.
  Consequences:
  - a prompt needs at least 128 prefilled tokens and a shared prefix of at least 128 tokens to hit (the shared prefix
    rounds down to the unit, losing under 128 tokens);
  - a hit covers any shared prefix of a stored context, also below 4096 tokens and across sessions that share a
    system prompt; a repeated prompt restores all but the last (under 128) tokens of its context;
  - reply tokens are never cached: a chat continuation hits up to the previous prompt's last unit boundary. With
    tools the chat template keeps earlier reasoning, without them it drops it, so the next prompt shares the previous
    prompt, not its decoded reply ("Sub-block hits" below);
  - a tail is stored per request and a newer tail of the same session replaces the older one; tails of different
    sessions that share a prefix each hold their own copy of it (at most 3.65 MB per request).
- **Builds.** Segments are keyed by the format (3), weights layout, config, block size, TP rank and size, and
  build ID (the sha256 of the synced `leo`, section 2). Older formats are not reused. Every new build
  starts with an empty cache; a same-build restart or preemption can reuse the stored blocks. Each rank indexes
  its SSD tier from file names; a background janitor checks every header, registers its checkpoints and deletes
  damaged files and files from other builds, layouts, configs, formats or TP positions (counted by reason in
  `stats.json` and the `resources` rows). Serving starts once that scan is done, at most 20 s after the store
  opens (logged as `prefix cache SSD index indexed=… ms=… files=… compatible=…`), so the first request after a
  restart can also hit below the block grid. The scan reads one small header per file: about 0.33 s for 19,000
  files (a full 64 GiB tier) by a rough Python check on one Mac, 2026-12-12, warm file cache (a cold one: not measured).
  The directory is shared by every build of a layout: **any** other `leo` binary started on it (an A/B build, a test
  build, a ctl-only change, a measurement sweep's build) deletes the files of the build that wrote them, and the
  next start of the standing build finds nothing to reuse (`invalid build` > 0, `compatible` 0). Run alternate
  builds with `-- --prefix-ssd-gib 0` when they only measure warm in-run reuse. `tools/prefix-cache-sweep.sh` and
  `tools/prefix-subblock-sweep.sh` move `<data>/prefix-cache` (or the swept layout's dir) aside on both Macs
  (`….standing-<session>`) before their first launch and move it back when they end, also on an abort or a signal;
  the cache sweep parks its own cache as `….sweep-<session>` for `--resume-on2` (delete it when no resume is
  wanted). Kill the session's shell with SIGKILL and the standing cache stays aside: move it back by hand. Even
  restored, the files only hit again under the build that wrote them.
- **Where.** `<data>/prefix-cache/<layout sha hex>/rank<r>/<key[0] hex>/<key hex>.blk`, one file per segment
  (v3 header with `parent_state_id`, the segment's rows and the keys of its shorter checkpoints, payload, sha256; a
  file that fails its check is deleted and counts as a miss), and `stats.json` beside them (with the checkpoint
  index's estimated bytes, about 2.5 KB per full block). Each rank stores a full copy of every segment: Leo's global
  KV cache is replicated (a single KV head; both ranks must have equal cache digests), so there is no half to
  shard. 3.65 MB per block per rank (890 B/token): a prefilled context of 16 Ki tokens stores 4 blocks, and 128 Ki
  tokens stores 32. The last input token of the prompt is decoded separately and does not enter those segments.
- **Budgets.** Each tier is LRU within its byte budget. The memory tier holds the blocks as host bytes, and its
  budget comes off the prefill guard's available-memory sample, with a credit only for the tier's bytes
  already occupied (section 8).
- **Writeback.** Every new segment is dirty until a writer thread (off the decode path) has written it; the writer
  drains dirty segments on its own, one at a time, in the background (blocks already evicted from memory first,
  then the most recently used), without forcing anything out of memory and without waiting at a put. A
  generation already on SSD (written by this process or an earlier one of the same build) is never written again.
  Dirty blocks still in memory share its budget; blocks evicted from memory before they were written (every block
  with `--prefix-mem-gib 0`) are held for the writer up to 1 GiB per rank beyond it, and past that the oldest are
  dropped (`spill_drops`). While the disk has less than 32 GiB free, or a write fails, the block stays dirty and
  is retried after a backoff (1 s, doubling to 60 s; `retrying`, `write_skips`; the warning is logged at a block's
  1st, 2nd, 4th, 8th, … failure). Writes are not fsynced: a torn file fails its checksum and is never loaded. A
  torn file whose header and length survived (a power loss after the rename) is still indexed and planned at the
  next start, since the janitor checks headers only; its load then fails the checksum, deletes it and is a miss
  (`invalid.damaged`), so it costs that hit, never a wrong restore or a desync (the vote stops at it).
- **Stop.** A clean stop writes the blocks still dirty, within 3.5 s: SIGTERM/SIGINT
  (`leoctl stop`, and the launcher stopping its ranks: SIGTERM, then SIGKILL 5 s later; the rank exits 143 / 130),
  BYE or EOF from the weights holder (before the exit 3), and the engine's clean end. A preemption takes the last
  path on both ranks: the launcher's SIGUSR1 drains rank 0's HTTP (`--drain-grace`), rank 0 drops its engine
  handle, `run_leader` sends `Shutdown` to rank 1, and each rank's engine returns Ok, flushes, and exits 0 (the
  supervisor waits grace + 30 s before any SIGTERM).
  The rank log shows `prefix cache flushed reason=… ms=… outcome=drained written=… skipped=… dropped=…`
  (`reason=the engine ended` after a preemption; a signal logs `stop signal sig=15` first), or a warning with
  `outcome=deadline` (time ran out) or `outcome=failed` (writes skipped or failed) and the blocks `left`; the
  same goes to `cache_events`. A SIGKILL, a crash or a fatal engine error loses only the blocks not yet written;
  with the background writer that is usually the last request's.
- **What a restart can reuse.** Requests store `prompt[..n-1]` (what prefill computed) at request end: full
  4096-token blocks plus one tail on the 128-token grid; generated replies are never stored. A restart hits only
  with the same build, config, weights layout and TP position, and only what reached SSD and survived its budget,
  the 32 GiB free-disk floor and other builds' janitors (above). The request row's `reopened_tokens` and
  `prefix.jsonl`'s `reopened_tokens` count the restored tokens read from files an earlier process wrote.
- **Logs.** The rank log has `prefix cache on mem_bytes=… ssd_bytes=…` (or `prefix cache off`) at launch and one
  `prefix` line per request; the rank's run dir has `prefix.jsonl`, one JSON line per request: `id`, `rank`, `at`,
  `ctx` (prefilled tokens), `planned` (rank 0's plan, tokens), `loaded` (segments this rank loaded),
  `agreed` (tokens restored, after the vote), `partial_tokens` (of those, in a segment cut at a checkpoint),
  `from_memory`, `from_ssd` (segments), `mem_tokens`, `ssd_tokens`, `reopened_tokens` (of `agreed`, by source;
  reopened: SSD files from before the restart), `restore_ms`, `vote_ms`, `inserted`, `bytes`, `tail_tokens`,
  `tail_bytes`, `tail_ms` (the new tail), `alias_bytes` (the checkpoint index), `serialize_ms` (live-cache read),
  `insert_ms`, `ssd_writes`, `ssd_write_ms`, `pending`, `pending_bytes`, `spill_drops`, `miss_cause` (`too_short`
  now means a context under 128 tokens).
- **Hazard: other weights, same layout.** The layout sha covers tensor names, shapes and offsets, not the weight
  values, and the cache's key has no weight revision. Weights changed with the same layout, under the same model dir
  (a re-export, a fixed checkpoint) or another one (a new checkpoint revision, e.g. 1017 and 1214), would restore
  stale blocks without any error: when switching revisions, park the cache on both Macs as section 4 ("Switching
  the checkpoint revision") does; for weights replaced in place, delete `<data>/prefix-cache/<layout sha>/` on both
  Macs.
- **Hazard: timing runs.** The cache is on by default and the SSD tier survives same-build restarts, so a timing run
  that repeats a prompt, within one launch or across launches (TTFT at 16K/128K, `http_speed`, the acceptance
  sweeps), measures hits, not prefills. Pass `-- --prefix-mem-gib 0 --prefix-ssd-gib 0` to time cold prefills, or
  check that every timed response has `usage.prompt_tokens_details.cached_tokens == 0`.
- **Usage.** Responses report the restored tokens as `usage.prompt_tokens_details.cached_tokens` (non-streamed, and
  the streamed usage chunk with `stream_options.include_usage`); 0 on a miss.
  The request row's `computed_tokens` counts the uncached prompt tokens (including the final decode input) and
  any replayed rows. Replay does not reduce the cached-token count.
- **Status.** `leoctl status` reads every host of leo.toml (this Mac locally first, the others over ssh) and prints
  one line per rank stats file and layout found there:
  `prefix cache <layout> rank<r>: mem=<bytes>/<budget> B (<n> blocks, <hits> hits) ssd=… misses=… pending=<n>
  (<bytes> B, <n> spilled, <n> retrying) spill_drops=… writes=… write_ms=… write_skips=… reopened=<n> blocks
  (<n> hits) startup=<compatible>/<files> files index=<ms>|running invalid=build:… foreign:… damaged:… pid=…
  updated=…`, or `prefix cache <host>: none`. The writer refreshes `stats.json` whenever it goes idle.
- Rank 0 decides how many tokens to restore (from its own index) and sends it with the request; both ranks load
  the segments, validate `parent_state_id` lineage (`state_id = sha256(parent_state_id || payload)`), cut the last one
  at the checkpoint, and vote on the longest common coherent chain (the partial element's word includes the kept
  rows), so a segment or alias missing, damaged, or from a differing generation on one rank costs hits on both,
  never a desync.
- **Sweep.** `tools/prefix-cache-sweep.sh` measures and checks the cache in one session on the lock host:
  `leoctl acquire --hosts all --timed exclusive --shm attach --timeout 900 --duration 1800 --
  bash tools/prefix-cache-sweep.sh "$PWD" <other host's ssh alias>`
  (`--dry-run <worktree> <alias>` prints the plan; `--resume-on2 <session dir> "$PWD" <alias>` resumes at the
  second cached serve). It writes `<state>/runs/<stamp>-prefix-cache-sweep/` with serves labelled `prefix-off`,
  `prefix-on1` and `prefix-on2`, and drives `crates/leo-rank/tests/prefix_e2e.rs` through `PREFIX_CASES`,
  `PREFIX_PHASE`, `PREFIX_OUT`, `PREFIX_REF` and `PREFIX_W_TOKENS`; `tools/prefix-cache-report.py` summarizes it.
- **Sub-block sweep.** `tools/prefix-subblock-sweep.sh` is the one-session study of sub-block hits (header of the
  script: preparation, phases, environment): the exactness probes of the new build on off-grid and on-grid cohorts
  and the base build's on-grid control (`tools/prefix-subblock-cohort.py`, `tools/prefix-subblock-probe-report.py`),
  then scripted thinking-mode workloads (`tools/prefix-subblock-workloads.py`: multi-turn sessions of 8K-190K tokens,
  an agent trace with tools, short chats, few-shot prompts, an interference case) served by the new build, the new
  build with the cache off, and the base build, sent by `tools/prefix-subblock-client.py` and summarized by
  `tools/prefix-subblock-report.py` (hit rate, tokens lost against the true common prefix, TTFT per turn index,
  TTFT saved per restored token and the break-even, the prefix log columns above, the beside-stream's per-token
  interval). `leoctl acquire --hosts all --timed exclusive --shm attach --timeout 900 --duration 14400 --
  env WL=<dir> COH=<dir> bash tools/prefix-subblock-sweep.sh <new worktree> <base worktree> <other host's ssh alias>`
  (`--dry-run` prints it); an optional `ab` phase pairs the new build with an alternate build in a served A/B.

**Sub-block hits (2026-12-12, two Macs, unthrottled).** One `tools/prefix-subblock-sweep.sh` session (default 4 GiB
memory + 64 GiB SSD cache, d5, thinking mode at T 1.0 and top_p 0.95 as the server forces, scripted replies; the new
build against main's build at the change's base, which hit whole 4096-token blocks only; the cold arm has the cache off
and ran the first three turns of each session). Hit rate = tokens restored of context tokens; TTFT and per-stream decode
speed are medians over the requests of the workload.

| Workload | Hit rate base → new | Tokens lost against the true common prefix, base → new | TTFT p50 ms base → new (cold) | Decode tok/s p50 base → new |
|---|---:|---:|---:|---:|
| 10-turn session, 8.4K → 32.6K | 75.9 → 83.8 % | 16,950 → 694 | 2,369 → 1,661 (3,716) | 108.4 → 110.9 |
| the same, earlier reasoning carried | 77.7 → 84.0 % | 13,265 → 209 | 1,907 → 1,455 | 106.9 → 104.7 |
| 64K session, 3 turns | 62.3 → 65.2 % | 5,824 → 64 | 4,312 → 2,021 (20,123) | 99.5 → 106.7 |
| 190K session, 2 turns | 49.5 → 49.7 % | 949 → 53 | 1,991 → 1,608 (turn 2) | 94.8 → 93.2 |
| two interleaved sessions, 10 turns each | 77.6 → 83.9 % | 26,823 → 1,095 | 2,359 → 1,526 (3,869) | 108.4 → 115.9 |
| agent trace, 12K system prompt + tools, 14 rounds, 2 sessions | 82.9 → 90.2 % | 57,416 → 1,480 | 2,175 → 1,154 (4,273) | 96.9 → 103.6 |
| 1.6K shared system prompt, 12 independent queries | 0 → 75.7 % | 16,720 → 1,232 | 1,135 → 469 (967) | 90.8 → 98.3 |
| 6-turn short chat | 0 → 66.5 % | 6,630 → 358 | 941 → 606 (641) | 83.3 → 95.4 |
| few-shot, ≈ 490-token shared prefix, 20 prompts | 0 → 70.2 % | 9,272 → 1,976 | 322 → 262 (323) | 121.3 → 121.8 |

A restored token saved 0.26 ms of TTFT (median; p10 0.15, p90 0.36); the smallest restores measured (256 and 384 tokens)
saved 30 and 58-92 ms, and every hit saved time, so `MIN_HIT` stays one unit (128). A tail insert at the end of a
request cost 2.7-9.4 ms (p50) on the rank and 5-23 ms in all; a stream decoding beside kept a per-token p50 of 17.2-17.4
ms, with a longest gap of 0.69-0.74 s while a hit request ran. The 128-token unit is an offline choice (token counts of
the same scripted workloads, no hardware; `cargo test -p leo-rank --test prefix_reuse -- --ignored --nocapture`): 64 /
128 / 256 tokens restore 84.0 / 83.8 / 83.5 % on the 10-turn session and 81.8 / 70.2 / 46.8 % on the few-shot prompts.
Independent queries that share a prefix each store their own tail.

**Deep off-grid hits: chunks counted from the hit.** A text request that hits at 65,536 tokens or deeper, off the block
grid, and brings at least 4,096 new tokens runs its prefill in chunks counted from the hit where they make an even number
of chunks, unless the last would be shorter than a row per 512 tokens of context. Every other request keeps the block
grid (the rule and why: docs/design.md section 1, item 8). There is no switch. To see which one a request took, look at
its `leo.prefill_chunks` rows with source `compute`: from the hit, the first has 4,224 rows and starts 128 tokens before
the hit, and the others start whole blocks after the hit; on the grid, the first has the replay's 128 rows. The prefix
cache stores the same block ranges either way.

**Deep off-grid hits: the cohort.** The off-grid cohort stops at P = 6,016 and suffixes of 256 tokens.
`tools/prefix-subblock-cohort.py CORPUS_DIR OUT_DIR --deep Python-3.12.11.tar.xz` writes one for long tool outputs behind
a long cached context: 16 prompts (books and source files) with P near 65,536 and 129,024, off the block grid, two
suffixes each of about 5,000 to 16,384 tokens, in 9 shards for one lease each. Run them with 256 tokens per direction (the
manifest names the number, the report refuses another), the file at the same path on both Macs, and report all shards
together:

```
leoctl acquire --hosts all --timed exclusive --shm attach --timeout 1800 --duration 300 -- \
  leoctl run -- probe prefill --parts replay --collective tp --replay-jsonl <dir>/deep-shard-0.jsonl --replay-max-tokens 256
tools/prefix-subblock-probe-report.py deep <dir>/deep-manifest.json --rank0 <records>... --rank1 <records>...
```

- The suffixes of one hit share the cold prefill up to the last block boundary they have in common; prefills cut there
  equal the uncut one bit for bit.
- The full-span lookback is run as a **short span**: from the block boundary three whole blocks before P's own block. A row
  reads at most 127 earlier rows per layer through the sliding window and the restored global rows are exact, so what the
  first replayed chunk rounds differently (its window starts empty) reaches 40 x 127 = 5,080 rows past that chunk at most,
  short of P. This is not taken on trust: shards 0 and 1, one prompt at each depth, also replay the whole prefix
  (`proof_suffixes`), the probe fails unless cache, taps and first logits are equal bit for bit, and the report refuses a
  short span at a depth without such a proof. Run those two first.
- Each record names the plan of the cuts (`grid`: replay and suffix cut on the absolute block grid; `hit`: the replay's
  last 128 rows and the suffix's first block in one forward, then blocks counted from the hit), the lookback used and the
  rows of every forward; the report checks each against the plan it names. The probe takes the plan serving takes. A
  lookback under 128 always cuts on the grid.
- The gate is the full span's pooled paired ΔNLL, within ±0.005 nats/token, over the cases serving cuts from the hit (the
  report computes the rule itself and shows how they spread over depth, text and suffix length). A case the rule keeps on
  the grid never counts, whatever plan it ran on. The gate's cases must all have run on one plan: the grid for a baseline,
  else the hit. The lookback 128 and the splits are information.
- `deep-compare` pairs two builds' or plans' records by prompt, over the same cases, and requires an equal cold side and,
  where the cuts are equal, an equal hit side.

**Off-grid hits: the gate and its result (2026-12-12, the same session).** `probe prefill --parts replay`, both ranks,
real TP, 96 off-grid and 64 on-grid cases:
- the on-grid records of the two builds were equal in all 64 cases;
- 15 full-span cases that a cold prefill must equal (empty suffix, or P on the grid) differed in 0;
- with a suffix at an off-grid P and the full-span lookback the paired ΔNLL against cold was −0.00118 nats/token (95 %
  [−0.00487, +0.00253], 38 cases, rounding-only chunking), inside the ±0.005 gate of docs/design.md section 1, item 8;
- with the 128-token lookback it was −0.039 ([−0.051, −0.027], 34 cases), the policy of the design decision below;
- both ranks' records agreed in all cases.

QET A-D passed on the new build with both ranks equal; its B = 1 d5 and plain bench tokens and logprob bits (identity +
primer, 8 prompts each) equalled main's build's bit for bit, and served = bench held (cache off). B = 1 decode (d5, 128
and 2K prompts, three interleaved A/B pairs) was 89.2 / 90.4 tok/s against 89.8 / 91.2 on main, within the run-to-run
spread, and cold TTFT at 128 / 2K / 16K tokens 157.6 / 737 / 4,384 ms against 156.2 / 734 / 4,383 ms.

**Deep off-grid hits: the gate and its result (2026-12-23/24, two Macs).** The cohort above on chunks counted from the
hit, 256 tokens per direction, six of its nine shards: 16 of the 20 full-span cases that serving cuts from the hit. They
come from 10 prompts (PG-19 prose and Python source) with 65,664 to 130,944 cached and about 5,000, 8,192 or 16,384 new
tokens:
- the paired ΔNLL against cold was +0.0017 nats/token (95 % [+0.0002, +0.0031]), inside the ±0.005 gate;
- with the 128-token lookback it was +0.0009 ([−0.0010, +0.0025], the same 16 cases);
- 8 of these cases (6 prompts) also ran on the block grid's cuts: new minus old was −0.0000 ([−0.0037, +0.0028]) with the
  full span. This shows no difference, but does not exclude one of that size;
- both ranks' records agreed in all cases, and both builds' cold sides were equal bit for bit.

**Deep off-grid hits: the served effect (2026-12-24, two Macs, unthrottled).** 112,640 cached tokens, thinking on, T 1.0,
top_p 0.95, one request at a time, text only (`--no-vision`, not the default), `--prefix-mem-gib 1 --prefix-ssd-gib 0`,
three launches of one build that has both cuts, with the two chunks in series. `prefill_ms` on rank 0, means over the
texts, and the change with its 95 % interval (Student's t over the texts, or the pairs):

| New tokens | Texts | Grid, ms | From the hit, ms | Change, warm pages | Change, cold pages (pairs) |
|---:|---:|---:|---:|---:|---:|
| 5,000 | 12 | 1,971 | 1,554 | −416 ± 35 | −634 ± 151 (6) |
| 8,192 | 12 | 2,556 | 2,307 | −249 ± 21 | −200 ± 29 (6) |
| 16,384 | 17 | 4,888 | 4,631 | −256 ± 37 | −236 ± 85 (9) |

- Warm pages: each text ran on both cuts, after its Engram rows had been read. TTFT fell by the same amounts within 7 ms.
  One text of 16,384 is left out: another client's request ran beside it.
- Cold pages: unseen texts, a different one of the same kind and length on each cut. With the six earlier cold pairs, at
  129,024 cached tokens and with vision on, the cold saving is 606 ± 106, 200 ± 23 and 182 ± 112 ms.
- 10,240 new tokens stay on the grid in both arms: +4 ± 31 ms between them (three pairs, cold pages), as it should be.

**On-grid hits with replay (2026-12-07, two Macs).** Three matched HTTP pairs with d5, 4,353-token prompts, a
4,096-token memory hit, SSD disabled; the block probe used one 4,096-token block already in host memory for restore:

| Block format | Cold / hit TTFT p50 | Payload per rank | Serialize / restore p50 |
|---|---:|---:|---:|
| Global + window (before) | 2,419 / 240 ms | 6,348,824 B | 14.98 / 0.135 ms |
| Global only + replay | 2,190 / 336 ms | 3,645,440 B | 9.31 / 0.155 ms |

The samples came from separate launches. They show a longer memory-hit TTFT with replay, but do not establish a change
in cold TTFT.

**Replay quality, same date.** `probe prefill --parts replay` compared cold and hit scores on each path's own greedy
continuation (128 tokens per direction; 52 suffix cases across 43 prompts, including 40 PG-19 excerpts). At W = 128 the
mean of the two directional ΔNLLs (hit minus cold) was −0.03452 nats/token (95 % prompt-cluster interval [−0.04593,
−0.02372]); the cold- and hit-generated continuations gave −0.00742 and −0.06162 respectively. These are scores on
model-generated text, not a quality improvement on independent answers. On the same 12 legacy suffix cases, W = 128 /
512 / 1024 / 2048 gave −0.01864 / −0.00598 / −0.00208 / −0.00278; convergence was not monotone. Full 4,096-token replay
matched cold cache, logits, scores and DSpark bit for bit in all 12 controls. The two ranks agreed bit for bit in all
100 replay comparisons.

Design decision (2026-12-07): use the official 128-token prefix-hit policy despite the missed ±0.005 ΔNLL band and the
non-monotone sweep. Those empirical thresholds are waived; the cold/no-hit and rank-exactness requirements are not.

## 7. Stop and failures

- Plain `leoctl stop` matches the exact installed `leo-rank` path on each host. Before signalling, the
  stop script rechecks the command. This includes ranks with no `launch.json` record: it can stop a second job
  started from the same installed path. It checks both hosts for survivors (exit 0 if verified; 1 listing
  survivors otherwise). Under a committed epoch it requires an all-host lease with shm none or attach (75
  without one) and leaves the cooperative supervisor alone. With no epoch it also attempts to stop any leftover recorded service.
- `leoctl stop --service` stops only the cooperative supervisor and its front and child (if any), from any shell
  on the lock host outside a lease (75 under one). The PID comes from a nonterminal `service.json` record, and
  the live process must match `leoctl` (including `leo ctl`). It leaves an acquire session and its ranks alone.
  It succeeds when the service is already stopped and exits 1 if the supervisor is still running after 60 s or reports
  `stop_unverified`. It does not emit the global `stopped` JSON event.
- A rank that dies ends the other: the transport's GPU spin gives up after about 2 s (6e6 polls), the host
  watchdog fires at 5 s, and the launcher stops the rest (SIGTERM, 5 s, SIGKILL). The acceptance gate
  (`http_e2e.rs` `PEER_LIMIT`) is the spin bound plus 1 s for the survivor's exit and the launcher's status
  write: **3 s** from `kill -9` to the stream's end and to both ranks ended, mid-stream and idle. Measured
  0.97–1.83 s under plain decode and 0.87–1.37 s under the DSpark default, with the kill landing inside speculative
  cycles (section 8, "Acceptance results").
- **A live but stalled peer.** During JACCL mesh polling, 60 s without a successful completion on **any**
  wire ends the waiting rank. The first check follows 1,024 empty polls, then roughly every 100 ms. Look for
  `[jaccl] fatal:` in `rank<r>/log`: reason, operation, input bytes, wire, peer, queue pair and collective
  completion count. A detected transport error can end it earlier. The rank calls `_exit(6)` without flushing or
  releasing an incomplete result to GPU consumers. Check `status.json` for rank exit 6 and the launcher's
  first failure; it stops the other rank as above. This is not a deadline on a whole prefill or an idle server,
  nor does it cover TCP bootstrap, a blocked driver call or a suspended local process. See docs/design.md §2.

  Two Macs, 2026-12-23, two links, unthrottled. Times in seconds from rank 1's stop marker or signal to
  `leoctl` returning with both ranks ended, a subsequent `hello` succeeding in the same lease, and the lease
  ending (including restoring the prior install). A fresh exclusive attach succeeded after each release.

  | Fault | Both ended | `hello` done | Lease released | Rank 0 / 1 exit |
  |---|---:|---:|---:|---|
  | `failtest --case jaccl-sum`, 655,360 bytes per rank | 61.2 | 62.7 | 72.3 | 6 / 143 |
  | `failtest --case jaccl-gather`, 655,360 bytes per rank | 61.2 | 62.9 | 72.8 | 6 / 143 |
  | SIGKILL the stopped rank in `jaccl-sum`, the same size (from kill) | 1.4 | 3.0 | 13.0 | 143 / 137 |
  | SIGSTOP during served prefill | 66.9 | 68.5 | 78.4 | 6 / 137 |

  Both cases now send 517,120 bytes per rank (section 5), as a two-row verify's gather. `jaccl-gather` at that size, one run on
  2026-12-24: both ended after 61.3 s, rank 0 / 1 exit 6 / 143, rank 0 with `no progress for 60002 ms` on wire 1. `jaccl-sum`
  has not run at that size.

  On SIGKILL the survivor logged TpAllSum control EOF, **not** a UC queue-pair error, before launcher SIGTERM.
  For the served case, stop only the verified local rank of your own exclusive, duration-bounded launch, here
  2 s after streaming HTTP 200 on an uncached 32,930-token request. Rank 0 timed out in a 40 MiB `all_sum`;
  the client saw EOF at 60.8 s with no data events or `[DONE]`. The stopped peer needed the launcher's SIGKILL.
  Use a separate step deadline for every launch and leave time to stop the pair and restore before lease expiry.
- A leoctl killed with SIGKILL can leave its local rank; the next launch refuses (exit 4) until `leoctl stop`.
- On a handled SIGTERM the serving rank flushes unwritten prefix blocks to SSD first (section 6, "Prefix cache"),
  within 3.5 s. A fatal JACCL exit or SIGKILL skips this.

## 8. Acceptance

### How to rerun

On the lock host, from the repo, with a segment resident (`leoctl segment --json` reports `"state":"resident"`), and
for the DSpark checks the workload prompts (`<data>/workloads/workloads.jsonl`: 20 GSM8K, 20 HumanEval and 20 MBPP
prompts) on both Macs. Build, check and find the client binary first:

```sh
CARGO_BUILD_JOBS=6 cargo build --release --workspace && tools/check.sh
TB=$(cargo test --release -p leo-rank --test http_e2e --no-run --message-format=json \
     | jq -r 'select(.executable != null and .target.name == "http_e2e") | .executable')
```

With the segment resident (`leoctl segment --json` before the acquire), write one session script and run it in ONE
`leoctl acquire --hosts all --timed exclusive --shm attach` (e.g. `--timeout 1800 --duration 2700`). Log each
step's exit code to a summary file in a session dir under `<state>/runs/`, and take each run dir from the `--json`
events (`exited` for `run`, `ready` for `serve`; section 11). The steps, in order:

1. `leoctl sync` (record `<state>/install.txt` before and after), `git rev-parse HEAD`.
2. Bench references: `leoctl run --json -- bench --identity --regression-prompts --warmup 1 --reps 5 --prompt-tokens 128 --tokens
   256` and `-- bench --warmup 1 --reps 5 --prompt-tokens 2048 --tokens 256`, for each decode mode to compare
   (`--configs`, `--identity-config`); for DSpark also the workload prompts (`bench --reps 0 --prompts-jsonl F
   --prompts-tokens 512`).
3. `leoctl run --json -- regression`.
4. Per launch: `leoctl serve --json --label L` in the background (record its PID), wait for its `ready` event and
   time launch → the first 200 on `/v1/models`; run the client's ignored tests; then `leoctl stop` (exit 0 = no rank
   left), wait for the serve PID, and grep both rank logs for `error|abort|failed|panic`.
   - serve 1: `LEO_E2E_BENCH=<bench128 dir> LEO_E2E_BENCH_2K=<bench2k dir> LEO_E2E_LONG=1 "$TB" --ignored --exact
     --test-threads=1 served_equals_bench cancel_then_next_is_exact http_speed` (plus `served_workload_equals_bench`,
     `http_filler_speed`, `sampled_request`, `sampled_speed`, `thinking_request`, `tool_call_round_trip` as needed);
   - three more launches for the peer kills: `LEO_E2E_KILL=1` (rank 1 mid-stream), `LEO_E2E_KILL=0` (rank 0),
     `LEO_E2E_KILL=1 LEO_E2E_KILL_IDLE=1` (rank 1 idle), each with `LEO_E2E_KILL_LABEL=<the serve's label>` and
     `"$TB" --ignored --exact peer_kill`.
5. `leoctl stop; leoctl status`, then `leoctl segment` after the acquire.

The client is `crates/leo-rank/tests/http_e2e.rs`: its normal tests check the client against leo-server over a
fake engine; its `#[ignore]` tests are driven by the session (environment, including `LEO_E2E_OUT` for the request
log and `LEO_E2E_CONFIG` for the decode mode, in its module doc). The three regression prompts exercise chat,
streamed and non-streamed, not the gate's forced continuations. Served output is compared with `leo-rank bench`'s
files bit for bit: per generated token its bytes and the exact f32 bits of its logprob, then the whole text and
`usage`. The server has no `ignore_eos` while plain bench biases EOS by −100, so a plain served answer is bench's on a
prefix: either all 256 tokens (`finish: length`) or fewer with `finish: stop`. Memory during a session:
`tools/mem-sample.py` on both Macs.

### Acceptance results

Two Macs, resident segment. "2026-12-01" is the plain-decode session and the DSpark session of that day; served == bench
(plain and d5) and the cancel cases (plain) were checked again on 2026-12-02 on the deepseek-recipe chat path.

| design.md §1 item | Measured | Gate |
|---|---|---|
| Served == bench, bit for bit (per token its bytes and the f32 bits of the logprob, then text and usage; 5 identity + 3 primer prompts, chat, some also as completion ids, streamed and not) | 18/18 with default d5, `--decode plain` and `--decode d1` (2026-12-01); d5 and plain again 2026-12-02 | equal |
| Workload prompts (GSM8K, HumanEval, MBPP × 20, ≤ 512 tokens, chat) | d5 60/60 and plain 60/60 equal to bench (2026-12-01) | equal |
| rank 0 = rank 1 | every bench digest equal, greedy and sampled; the same seed again gives the same tokens, logprob bits and cycles | bit-identical |
| Cancel, next request exact | a disconnect during decode, a stop string, a disconnect during a 2K prefill, two queued requests: the follow-up equals bench, launch `ready`, no error logged; plain and d5 | exact |
| Peer kill, plain decode (2026-12-01) | both ranks ended 1.76 s after `kill -9` of rank 1 mid-stream, 1.83 s of rank 0, 0.97 s of rank 1 idle | ≤ 3 s |
| Peer kill, d5 (2026-12-01) | 0.87 s, 1.37 s and 1.15 s in the same cases | ≤ 3 s |
| Launch → ready (`leoctl serve` start to the first 200 on `/v1/models`) | default 5.40–5.62 s, plain 5.10–5.49 s, d1 5.50 s; rank `load_s` 4.17–4.97 s | ≤ 6 s |
| `leoctl stop` | exit 0 and no `leo-rank` on either Mac after each launch | none left |
| Thinking request, tool-call round trip (2026-12-02) | reasoning and content non-empty; one `get_weather` call, then an answer from its result; full and streamed the same text | pass |
| Plain decode, 128-token prompt | harness 87.90 tok/s (median of 5): **missed**; over HTTP 91.51 tok/s: passed (2026-12-01) | ≥ 90 harness, ≥ 88 HTTP |

A plain served answer is compared by the prefix rule above. DSpark references (`identity-leo@d<K>.json`, decoded as
served) and every workload record (no bias, ending at EOS) are compared exactly: the served tokens are the reference's
without a final EOS, `finish: stop` when it ended with EOS, else all `max_tokens` with `finish: length`. A sampled d5
answer differs from plain's for the same seed by design.

### One request alone: speeds

Two Macs, unthrottled, no prefix hit. tok/s is per request (n − 1) / (t_last − t_first) over the SSE token stamps,
median over requests, unless said otherwise.

| What | Measured | Date, conditions |
|---|---|---|
| TTFT at 128 / 2K / 16K tokens | 157.6 / 737 / 4,384 ms | 2026-12-12, d5, cold |
| TTFT at 128K tokens | 36.66 s | 2026-12-04, d5, served |
| TTFT at 128K tokens, natural text | 45.3 s with a warm MLX cache, 48.2 s cold | 2026-12-14, d5, `--mem-trace`, one run each |
| Server `prefill_ms` at 4,630 / 16,630 / 32,930 tokens, repository text | 1,730 / 5,008 / 9,637 ms | 2026-12-18, medians of 32 |
| Decode, d5, 128 / 2K-token prompts | 89.2 / 90.4 tok/s | 2026-12-12, bench |
| Decode, plain, 128-token prompt | 88.8 tok/s | 2026-12-04, served |
| Served d5, code / GSM8K | 156.4 / 139.4 tok/s | 2026-12-06 |
| Served d5, thinking (T 1.0, top_p 0.95) | 120.2 tok/s | 2026-12-06 |

### Fused sampler and adaptive speculation

2026-12-02, one session and a confirmation session of the revised depth policy (docs/dspark.md section 11 has the
speculative-sampling bench table), tok/s median:

| Served setting | code / GSM8K / prose, d5 | the build before |
|---|---:|---:|
| Thinking T1/top_p .95 | 107.0 / 106.7 / 86.9 | 103.5 / 107.7 / 76.8 |
| T.6/top_p 1 | 164.0 / 139.5 / 86.7 | 161.8 / 137.8 / 82.8 |
| T.7/top_p 1 | 164.6 / 133.1 / 87.0 | 161.1 / 132.1 / 83.3 |

- Plain sampled serving, fused GPU sampler against the host sampler before it: thinking T1/top_p .95 88.0 / 62.7 tok/s,
  T0.6/top_p 1 89.1 / 75.9, T0.7/top_p 1 90.0 / 76.0. The recipe resolves non-thinking requests to top_p 1.0.
- Depth-1 share of the bench cycles with the revised policy: greedy GSM8K 10% (63% with the first policy), sampled GSM8K
  11–19% (68%), prose 78–82%.

### Sampled DSpark efficiency (thinking mode)

Per-request DSpark cycle logs (`{"event":"dspark_request",...}` on both ranks, written on `RankSpec::drop`) and
`tools/dspark-trace.py` record per-(depth, R) cycle ms, R histograms, depth-1 share, and reasoning-vs-answer phase
splits. Run the analyzer on any serve run directory paired with its `http_e2e` client JSONL:

```sh
python3 tools/dspark-trace.py \
  --run baseline:<serve-run-dir>:<http.jsonl> \
  --run candidate:<serve-run-dir>:<http.jsonl>
```

For an A/B, build each worktree and the `http_e2e` test binary before taking the lock, then run mirrored passes
(`baseline..candidate`, `candidate..baseline`) inside one `leoctl acquire` with the resident segment, restoring the
standing install on exit. Each pass serves `http_e2e` `sampled_speed` (`LEO_E2E_CONFIG=leo@d5`,
`LEO_E2E_SPEED_N=gsm8k=10,humaneval=5,mbpp=5,prose=5`: 25 requests per setting, `thinking` at 1024 tokens, `t0.6` and
`t0.7` at 512).

Measured so on 2026-12-03, before and after the sampled wide tiles from R = 3, the pruned verify tail and the
sampled-only depth rule (τ: tokens per cycle; d1%: the depth-1 share; two values are the two passes):

| Setting / set | τ | d1% | ms/tok | served tok/s |
| --- | ---: | ---: | ---: | ---: |
| `thinking` all | 1.976 → 2.129 | 71.7% → 54.2% | 10.213/9.888 → 9.857/9.665 | 102.8/107.4 → 113.7/115.4 |
| `thinking` code | 2.055 → 2.461 | 70.1% → 31.4% | 9.744/9.417 → 9.097/8.935 | 101.6/104.4 → 110.4/112.4 |
| `thinking` gsm8k | 3.020 → 3.220 | 22.3% → 8.7% | 8.532/8.314 → 8.123/7.975 | 117.4/119.9 → 123.7/126.5 |
| `thinking` prose | 1.650 → 1.660 | 85.1% → 79.9% | 11.502/11.132 → 11.378/11.136 | 84.8/87.7 → 88.2/90.1 |
| `t0.6` all | 2.237 → 2.319 | 64.6% → 56.2% | 9.477/9.224 → 9.167/8.997 | 137.1/140.6 → 143.4/145.7 |
| `t0.7` all | 2.205 → 2.341 | 64.4% → 56.0% | 9.550/9.341 → 9.118/8.963 | 138.7/140.6 → 141.4/142.7 |

- Cycle p50 ms on the final build in thinking mode (pass 1 / pass 2): `d1R2` 17.88 / 17.70, `d5R2` 20.05 / 19.95, `d5R3`
  25.13 / 24.99, `d5R4` 27.72 / 27.63, `d5R5` 30.17 / 30.19, `d5R6` 32.81 / 32.74. The wide tiles took `d5R3` from 28.20
  / 27.84 to 25.22 / 24.91 and `d5R4` from 30.15 / 29.62 to 27.82 / 27.62.
- The depth rule alone: τ 1.961 → 2.144, d1% 72.7 → 53.1, ms/tok 10.132 / 10.005 → 9.800 / 9.778, served 107.0 / 108.1 →
  113.8 / 114.3 tok/s in thinking mode; 145.1 / 144.2 → 142.3 / 143.8 at T 0.6.
- Scaling the draft's temperature by β = 0.9 or 1.1 did not beat 1.0 on served tok/s (106.7 and 104.9 against 107.0 /
  108.1) and was not kept.
- QET passed, greedy output was unchanged and the ranks agreed.

### One request alone: drafting by survival

2026-12-24, two Macs, one stream, thinking on, T 1.0, top_p 0.95: the rule for a sampled request alone (docs/dspark.md
section 5, "Drafting by survival") against the adaptive depth and the keep rule before it. Both rules ran in one build,
alternating by request in one process, in two launches; 22 pairs of requests, each pair one prompt decoded to 640 tokens
by each rule. Measured at the client. The build was main at b1dff03a with this rule and a switch between the two rules
per request, which is not in the tree.

| | before | survival |
|---|---:|---:|
| tok/s, pooled | 102.8 | 107.0 |
| tokens per cycle | 1.85 | 2.17 |
| gap between streamed pieces of text, p95 | 22.6 ms | 25.3 ms |
| gap between streamed pieces of text, p99 | 28.1 ms | 27.1 ms |
| longest gap | 48 ms | 53 ms |

**+4.2 % tok/s** (95 % interval 1.4 to 7.1), the geometric mean of the pairs' ratios, its interval by Student's t on
their logarithms; **prose alone −1.6 %** (−5.8 to 2.7), no gain shown. The interval excludes 0, but it does not show
that the true gain is at least 1.5 %. By kind of prompt, with so few pairs that a kind alone is only indicative:

| prompts | pairs | tok/s | 95 % interval |
|---|---:|---:|---:|
| code | 7 | +4.2 % | 0.9 to 7.5 |
| prose | 7 | −1.6 % | −5.8 to 2.7 |
| 4.6K tokens | 4 | +11.7 % | 2.6 to 21.5 |
| 16.4K tokens | 4 | +7.8 % | 1.3 to 14.7 |

The replay that chose the rule had projected +3.7 % on 24 other prompts. Other sampling settings were not measured.

### Several requests: drafting by survival

2026-12-24 to 25 (UTC), two Macs, resident 1214, unthrottled, without vision, groups of two to eight streams: the rule for
sampled requests in a group (docs/dspark.md section 5, "Drafting by survival") against the adaptive depth and the keep
rule before it.

- **Build.** Main at bb72c417 with this rule and a switch between the two rules, which is not in the tree.
- **Turns.** Inside each group the rules took turns of 16 calls, four turns a unit, in ABBA or BAAB order drawn for each
  unit.
- **Requests.** Thinking requests at T 1.0, top_p 0.95, the others at the server's defaults; every second request thinks,
  but at eight short streams all or none. Caps of 300 to 2,500 tokens; an ended stream was replaced at once. The 16K texts
  share a prefix of about 15,000 tokens from the prefix cache. Four launches with two cells each, of up to 90 s.
- **Score.** The time each rule needs for a unit's tokens, summed over the units; the gain is the ratio of the sums, its
  95 % interval from resampling whole units. Times are rank 0's. The first call of a turn, which verifies the other rule's
  blocks, is left out.

| streams | gain | 95 % interval | units | p95 gap between tokens, before / new | tok/s, before / new | verify rows per call, before / new |
|---|---:|---:|---:|---:|---:|---:|
| two short | +3.1 % | 0.5 to 5.7 | 47 | 31.9 / 31.1 ms | 167.8 / 172.7 | 5.7 / 6.4 |
| two at 16K | +5.8 % | 2.9 to 8.9 | 47 | 30.4 / 30.2 ms | 159.9 / 168.6 | 5.1 / 6.2 |
| four, half short, half 16K | +2.0 % | 0.0 to 4.0 | 33 | 44.2 / 44.1 ms | 233.9 / 237.9 | 10.5 / 11.3 |
| six short | +2.3 % | 0.3 to 4.4 | 22 | 61.2 / 57.2 ms | 259.6 / 267.8 | 16.1 / 15.8 |
| seven, four short, three 16K | +2.5 % | 0.7 to 4.3 | 22 | 64.6 / 62.6 ms | 271.5 / 277.7 | 17.2 / 18.0 |
| eight short, thinking on | +0.7 % | −0.5 to 2.0 | 21 | 68.8 / 68.0 ms | 281.7 / 283.5 | 20.0 / 20.6 |
| eight short, thinking off | +1.1 % | −0.5 to 2.7 | 21 | 71.7 / 70.2 ms | 281.4 / 284.3 | 21.1 / 21.4 |
| eight at 16K | +1.4 % | 0.1 to 2.7 | 21 | 63.0 / 65.3 ms | 285.6 / 289.7 | 18.2 / 20.1 |

**The eight cells average +2.35 %** (95 % interval 1.64 to 3.07). **No gain is shown at eight short streams:** both
intervals include 0. The tok/s are the counted tokens over their time. They favour easy text when rules take turns, so they
are not the score.

At six short streams 2 of 24 units are left out, because one of their calls, of the rule before, took over 2.5 times the
cell's median. With them the cell gains 3.2 % and the average is +2.46 %.

A verify row cost, in the same calls (a straight line of the call's period less the draft pass over its rows), 1.3 to
1.5 ms at two streams, 1.9 at four, 2.0 at six, 2.1 at seven and 1.8 to 2.0 at eight: within a quarter of the 1.7 to
2.1 ms that the thresholds assume.

**Not measured:** three and five streams, which lie between counts that gain; other sampling settings; contexts of 64K
tokens.

### The 128K prefill's memory

Without a limit MLX's buffer cache, not the model, takes the memory of a long prefill: MLX keeps each freed buffer for
reuse (by default up to 1.5× the recommended working set), and buffers whose size depends on the visible keys are never
reused. Measured 2026-12-01 with `--mem-trace` and `tools/mem-sample.py`, collector off, natural prompts:

- The active arrays stay at the weights (153.3 GB) plus up to 6.6 GB through a 128K prefill. The cache grew to 28.1 GB
  per rank, plain and d5 alike, and to 37.5 GB over a served session of 16K, 128K, 128K, 16K and 2K prompts. In the
  2026-12-01 acceptance session free + inactive memory on host-b fell to 18.2 GB (d5) and 21.3 GB (plain) during the
  128K prefill (host-a 21.7 / 24.2 GB), below the 24 GB floor.
- With the 20 GB limit the served session's lowest available memory was 33.7 / 34.7 GB (host-b / host-a, d5; 27.0 / 28.1
  without), and a 128K bench prefill took 23.8 / 23.8 GB (plain) and 22.6 / 24.8 GB (d5).

**The limit** (`rank.rs` `MLX_CACHE_LIMIT`, 20 GB, set when a rank opens). The recurring buffers of a prefill fill about
20 GB; a smaller cache re-allocates and page-faults them. Single runs, plain bench TTFT in s against the unlimited
cache:

| limit | 16K (3 runs) | 128K (1 run) | max cache |
|---|---|---|---|
| none | 6.150 | 48.36 | 28.1 GB |
| 24 GB | 6.20 (+0.8 %) | 48.56 (+0.4 %) | 24.0 GB |
| 20 GB | 6.23 (+1.4 %) | 48.73 (+0.8 %) | 20.0 GB |
| 16 GB | 6.41 (+4.2 %) | 48.56 (+0.4 %) | 16.0 GB |
| 12 GB | 6.48 (+5.3 %) | 48.78 (+0.9 %) | 12.0 GB |
| 8 GB | – | 50.66 (+4.8 %) | 8.1 GB |

20 GB is the smallest that keeps 16K within the 2 % bound. In the session of the final build the TTFT changes were +0.6
% / +1.3 % at 16K (plain / d5) and −0.8 % / −0.5 % at 128K.

**The guard** (`leo_engine::MemoryGuard`) uses the tighter of the two ranks' idle budgets. Per host, the raw sample
`A_raw` from `leo-shm` counts free, speculative, purgeable and reusable pages plus an estimate of inactive file-backed
pages (the inactive count can lag). It does not count ordinary anonymous pages that would need compression or swap. A
zero or unavailable raw sample contributes zero.

```text
A_eff = A_raw + min(MLX_cache_now, 20 GB)          # the prefix tier's room is charged per request, below
floor_bytes = floor_gb + 480 MB retained Engram rows + vision reserve when enabled
max_prompt_tokens = max(0, floor((min(A_eff) − floor_bytes − 23 GB) / 25,000 B))  # fallback, before prefix charges
```

The 480 MB covers both payload and index across the rank's tables. It is reserved even when the rings are
empty at the idle sample, and is not credited back as MLX cache when full.

**The floor** is leo.toml's `[memory] floor_gb`, what the server leaves to macOS and other programs on each Mac: 16 GB by
default since 2026-12-25, a fixed 24 GB before. The launch preflight, the weight fill, the GPU tests and the probes keep
their own 24 GB.

- **What a lower floor means:** the prices do not depend on it, but every memory measurement in this section was judged
  against 24 GB, and none has been made at a lower floor. With less room macOS is more likely to compress or swap the
  memory of other programs.
- **It is not a hard limit:** in one band of budgets a hit's price is up to 0.9 GB too low, so the counted memory can end
  at 15.1 GB at the default. When the kernel re-sorts its file cache at once, the counted figure can fall much further,
  though little more memory is really taken ("What the 20 GB entry misses", below, has both). Set `floor_gb = 24` on Macs
  whose other programs need the room.
- **The measuring sessions in `tools/` still judge at 24 GB,** and `mem-sample.py` works out `steady_gb` with 24. A server
  they measure needs `floor_gb = 24`; at a lower one a session can fail although the server kept its floor. The `s3` phase
  of `mem-session.sh` expects refusals: it also needs `wait_s = 0`.

The cache credit prevents charging the already-occupied cache again; weights, draft, active MLX memory and prefix writer
staging get no such credit. The ranks vote after loading. At idle boundaries, with no running or admitting sequences,
rank 1 reports its local sample over the control TCP connection; rank 0 keeps the last budget if the reply is missing
after two seconds and retries later. The snapshot is frozen while busy. Inside the measured envelope (up to 131,072
uncached rows) a prefill is priced by the cache-limit ladder of the next section instead.

**Warm Engram tables.** Decoding reads the Engram tables through a shared file mapping, so the longer a server runs, the
more of them are resident: 35–66 GB per Mac on 2026-12-24. The kernel keeps used pages on its active list, and `A_raw`
counts file cache on the inactive list only, so a warm server would admit fewer requests than a fresh one. The counting
rule stays, because the kernel may compress idle anonymous pages before it takes *active* file pages. The ranks move the
tables' pages to the inactive list instead (`table_cache.rs`). That evicts nothing (host-a, 2026-12-24: 37.2 GB resident
before and after, available 82.4 → 103.9 GB), but these pages are then among the first the kernel takes when it needs
memory, and one it took is read from the SSD again.

- **How:** `madvise(MADV_DONTNEED)` on the mapping the model reads each table through (`EngramRows::deactivate`). The
  call clears marks of use only for pages mapped there, so those of this server's own reads. Pages that keep a mark move
  too, but with free memory at 0 the kernel puts them back on the active list. That happened on 2026-12-24 to 27 GB in 2
  s after a move through another mapping (host-a).
- **What it cannot do:** pages that only an earlier server read keep their marks until this server has read them itself.
  Every move takes such pages too, and when free memory runs out they can go back to the active list. So for a while
  after a restart with warm pages the budget can be too high by them. With an empty queue a server therefore moves
  nothing before it has admitted its first request, but its later moves have the same limit. The one case seen (host-b,
  2026-12-24, a move right after the start): all of eight 16K requests were admitted, and 18 of the 21 GB moved went
  back within 3 s. They stay clean file cache, but the kernel then compressed idle memory of other programs; the
  compressor had grown by 4 GB when the run was stopped. Nothing was swapped, and at least 33.7 GB stayed available.
  This is the price of counting these pages.
- **When:** at an idle sample while the budget is short, never while a request runs. Short means that some request does
  not fit `max_sequences` times, priced cold and by the fallback below: each queued one (also one whose prompt is mostly
  cached), or with nobody waiting a prompt of 131,072 tokens without output (56.3 GB of `A_eff` with eight sequences and
  the defaults; 64.3 GB with a 24 GB floor). Whole moves left 70–82 GB on the lower Mac (three sessions, 2026-12-24), so
  the next one comes after some 14–26 GB of new active pages (6–18 GB with a 24 GB floor). Rank 0 decides from the last
  agreed budget and tells rank 1 in the sample's request.
- **Before an admission:** a sample that is the first to find the budget short is repeated with the move before anything
  is admitted, and a request that arrives between two samples and does not fit that often gets such a sample. One that
  fits that often, priced cold, waits for neither.
- **How often:** at most every 5 s, unless requests wait and the last move raised the agreed budget by 1 GB or more:
  then the next follows at once. The first move for waiting requests has to foresee a burst, so it asks whether some
  waiting request does not fit `max_sequences` times. A second and a third ask only whether the requests that really
  wait, as many as run at once, do not fit together. After those they are admitted as they fit. An admission ends the
  series: the next move, also for new requests, comes at the earliest 5 s after the last one.
- **A long prompt that is mostly cached can start up to about 1.7 s later although it would have fitted.** All these
  tests price waiting requests cold, while admission judges a hit past the envelope by the steady bytes. On a short
  counted budget such a hit, even alone, can wait for one plain sample (when the budget is from before the last work)
  and up to three moves, the second and the third only after a gain of 1 GB each. The time is an estimate, three times
  the longest move measured with the time limit (0.58 s); no run has had two moves in a row.
- **How long:** the engine waits for it. Whole moves took 0.71–0.81 s on host-a and 0.68–1.28 s on host-b with 51–66 GB
  resident (served, 2026-12-24, one thread per table; more threads gained nothing). So a move stops starting pieces of 1
  GiB after 0.45 s, and the next one goes on from there, around the end of each table. That is roughly 6–15 GB (an
  estimate: whole moves of 0.68–1.15 s after real bursts gave back 11–23 GB). When a server refused streams that day it
  was 1.1–1.4 GB short, with 29 / 26 GB uncounted (host-a / host-b).
- **What changes:** the counted bytes. `T` and the process memory, which the *steady* bytes are made of ("Hits past the
  envelope", below), stay the same: a move raises the steady bytes only where the counted ones, or less file cache on the
  inactive queue than the floor, had kept them lower.
- **Other files' pages:** a rank moves only when at least 4 GB more file cache is uncounted than other files are known
  to leave. That is what remains after a whole move, or after several short ones that went round both tables and
  together gained less than 4 GB. After short moves that gained more, what remains stays due: an idle server repeats the
  move every 5 s while the budget is short, until a round gains less than that. The count is a lower bound.
- **In the log:** each move is one `Engram table cache given back` line: the uncounted file cache and the available
  memory before and after (bytes; after it with the live inactive count of `vm_stat`, since the usual one is up to 1 s
  old), the time in ms, and the pieces visited of all. A failure is logged once, and the usual sample stands. So it does
  when `vm_stat` takes over 250 ms after a move: the pages were moved then, although the line says otherwise.

Served on 2026-12-24, two Macs, unthrottled, default flags with `max_sequences = 8` and the 24 GB floor of that time
(host-a / host-b). The runs used successive builds of this change:

- **Admission:** of eight 16K requests at once, a server without the move admitted two (62 / 41 GB of the tables
  resident, 57.7 GB of `A_eff`; the third needs 58.8, the eighth 59.1). With its own move it admitted all eight (59 / 56
  GB resident, 82.4 GB). During that burst at least 54.9 / 42.9 GB stayed available, the kernel compressed 0 / 1.3 GB of
  other memory and swapped nothing; in a burst of eight without a move before it had been 0 / 5.6 GB.
- **A burst right behind another one,** at 58.6 GB: one move of 0.25 s, then all eight were admitted. A single request
  that arrived as an idle move began waited 0.29 s for it, although it would have fitted.
- **Decode:** cycles of eight streams right after a move against cycles without one, three pairs of rounds with the same
  prompts and seeds: mean +0.42 % (95 % interval 0.15 to 0.62), p95 −0.2 % (−1.2 to 1.4). Three of the six rounds ran
  beside other work on host-b; without them the mean is +0.67 %. Text and tokens were equal.
- **The move itself** with the time limit: 0.21–0.58 s on the slower Mac in seven moves.

The fallback's coefficients come from the 2026-12-01 bench runs of the 20 GB build (available after load minus the
lowest sample): drops of 21.1–22.3 GB at 16K and 22.5–23.6 GB at 128K, so 23 GB fixed (the 20 GB cache included). The 25
KB per prompt token is 3 KB resident and 22 KB of prefill transient. The resident part (`serve.rs` `KV_BYTES_PER_TOKEN`)
is measured (2026-12-07, `probe prefill --parts memory`, MLX active bytes after prefill and four decode steps, both
ranks): 2,779 B/token after a 16K prompt and 1,925 B/token after 128K (the layout's 890 B/token of compressed KV and
index rows, the fixed sliding windows and growth buffers), rounded up to 3,000. The prefill's peak above the resident
state was 7.0 GB at 16K and 7.1–7.2 GB at 128K, nearly independent of length. The 22 KB per token are therefore far too
much for long prompts, and only what has no measured price pays them ("Prompts up to 1M tokens", below, has the peaks past
128K). Units here are decimal unless marked GiB.

**What fits.** On 2026-12-07 a launch logged a prompt-only limit of 271,218, and a separate two-Mac serving check
completed a 284,005-token prompt with a launch limit around 406K. Neither is a fixed hardware ceiling: the live budget
on the more pressured host is the practical limit. Since 2026-12-25 a text prompt of 1M tokens is served, cached or not
("Prompts up to 1M tokens", below). A prompt of random token ids reads random Engram rows and dropped available memory by
25–49 GB from after load.

### Cold and warm prefill peaks, and the cache-limit ladder

Measured on 2026-12-14, unthrottled, natural text (exact prompt lengths), both ranks, the segment resident, the default
`d5`, the prefix SSD tier off and its 4 GiB memory tier on, every request sampled at temperature 1.0 and top_p 0.95 for
256 tokens. `tools/mem-session.sh` runs one served launch per phase with `--mem-trace`, `tools/mem-client.py` sends the
requests, `tools/mem-sample.py` samples each Mac every 0.25 s, and `tools/mem-report.py` builds the tables. Columns (GB;
two numbers are rank 0 / rank 1):

- *drop* is the raw available figure (`A_raw`) before the request minus its lowest value during it;
- *transient* is the highest MLX active bytes in the request minus the idle sample's;
- *cache* is the MLX buffer cache before and its highest value during the request;
- *growth* is *drop* minus the cache's rise: what the prefill took beyond the refill of its buffer cache.

Limit 20 GB:

| Case | TTFT s | transient | cache before → max | drop | growth |
|---|---:|---:|---|---|---|
| cold 2K | 1.8 | 3.7 | 0.2 → 3.8 | 5.4 / 5.6 | 1.8 / 1.9 |
| warm 2K | 1.0 | 3.6 | 20.1 → 19.8 | 1.8 / 2.1 | 1.8 / 2.1 |
| cold 16K | 6.4 | 7.5 | 0.2 → 14.1 | 17.3 / 17.6 | 3.3 / 3.6 |
| cold 40,632 | 14.6 (13.8–16.6 in four runs) | 7.7 | 0.2 → 19.0–19.2 | 20.8–21.9 | 1.8–2.9 |
| warm 40,632 miss | 13.8 | 7.7 | 20.1 → 19.3 | 1.7 / 1.8 | 1.7 / 1.8 |
| warm 40,632 + 512 hit (40,576 cached) | 0.6 | 0.84 | 20.1 → 20.0 | 0.3–0.4 | 0.3–0.4 |
| concurrent 40,632 + 2K (warm) | 18.4, 2.7 | 7.6 / 7.8 | 20.1 → 20.1 | 3.9 / 3.4 | 3.9 / 3.4 |
| cold 128K (cache 5 GB before) | 48.2 | 7.9 | 5.1 → 20.1 | 19.1 / 35.0 | 4.1 / 20.0 |
| warm 128K | 45.3 | 7.9 | 20.1 → 20.0 | 3.7 / 2.3 | 3.7 / 2.3 |

The first 128K prefill's drop of 35.0 GB on host-b included about 10.6 GB of file cache the Engram reads filled (host-a:
3.4 GB), which no counter of the guard prices and which the kernel can reclaim. Since 2026-12-24 a later idle sample gives
such cache back when the budget is short ("Warm Engram tables", above).

Each limit (drop, rank 0 / rank 1; TTFT in seconds, one run each; the 12, 8 and 4 GB rows are builds whose
`MLX_CACHE_LIMIT` was that value from the start, not a limit lowered at run time):

| Limit | cache max | cold 40,632 drop | cold 40,632 TTFT | hit TTFT | warm 128K drop | 128K TTFT |
|---|---|---|---:|---:|---|---:|
| 20 GB | 19.1–20.1 | 21.5 / 20.8 | 14.9 | 0.65 | 3.7 / 2.3 | 45.3 |
| 12 GB | 12.0–12.1 | 15.4 / 16.4 | 17.1 | 1.05 | 4.6 / 4.4 | 45.5 |
| 8 GB | 8.0–8.3 | 12.0 / 12.9 | 14.9 | 1.00 | 4.4 / 4.0 | 46.0 |
| 4 GB | 4.0–4.3 | 9.7 / 9.9 | 15.9 | 0.64 | 5.7 / 5.8 | 49.0 |

**Two allocator facts** (one Mac, 2026-12-14, `crates/leo-mlx/tests/memory.rs`, measured with MLX 0.32.5; the cache
limit, trim and recycling rules in `mlx/backend/metal/allocator.cpp` are the same in 0.33.0):

- Freed MLX buffers are not in `A_raw`, neither while they sit in the cache nor right after `clear_cache`. The guard's
  credit of `min(cache, 20 GB)` and the charge of the full limit are therefore not a double credit.
- `set_cache_limit` trims nothing by itself: the allocator trims after the next allocation, to the new limit. The pages
  a trim releases return to the system *late*: after 19–22 s in three runs, and only 0.7 of 3.2 GB within 60 s in two
  (`released_buffers_return_to_available_after_a_delay`). In the served runs the pages beyond a limit were released
  during the prefill and were back at its end.

**The model** (`leo_engine::Calibration`, `crates/leo-rank/src/serve.rs` `CACHE_LADDER`, `PREFILL_GROWTH`). A prefill of
`rows` uncached rows (the suffix, plus the 128-row replay window of a hit) under cache limit `L` of the ladder 20 / 12 /
8 / 4 GB is charged

```text
need(L) = L + G(L, rows) + KV(min(prompt + max_tokens, context)) + the reservations of running sequences
KV(n) = 3,000 B · n; for a prompt of more than 131,072 tokens with prompt + max_tokens ≤ context min(3,000 B · n, 160 MB + 2,300 B · n)
budget(L) = A_eff − max(0, cache_credited − L) − floor_bytes
```

where `cache_credited` is the larger of the ranks' `min(MLX cache, 20 GB)` that `A_eff` credits. A lowered limit gets
credit only for the part of the cache it keeps, since the pages it releases return late: with a warm cache a lower limit
saves nothing; it saves the *refill* of a cold cache. A request that is refused only for that has the cache trimmed
first and waits for the pages ("When memory is short", below). `G` is the largest measured growth, per step of rows and
per limit, times 1.1 and rounded up to 0.1 GB:

| rows up to | 20 GB | 12 GB | 8 GB | 4 GB | measured maximum (20 / 12 / 8 / 4) |
|---|---:|---:|---:|---:|---|
| 704 | 1.2 | 1.2 | 1.2 | 1.2 | 0.4 / 1.1 / 0.4 / 0.3 |
| 2,048 | 2.3 | 4.9 | 5.5 | 6.5 | 2.1 / – / – / – (the larger steps' values) |
| 131,072 | 4.5 | 4.9 | 5.5 | 6.5 | 4.1 / 4.4 / 4.9 / 5.9 |

`G` is not the transient (7.9 GB at its largest): it is the memory beyond the cache's refill that the floor must
survive, measured as the raw drop. `crates/leo-rank/src/rank.rs` tests that every measured case above is charged at
least its measured drop. The engine picks the largest limit at which `need ≤ budget`, only when nothing runs; the limit
returns to 20 GB at the next tick after it goes idle (docs/design.md section 4, "Memory ledger"). A rank only calls
`set_cache_limit`, so no result changes.

The table was measured with a lone prefill in slices of up to four chunks. Since 2026-12-23 five grid pieces left after a hit
off the grid run as 3 + 2 instead of 4 + 1 (docs/design.md section 4, "Prefill slices"), so the last one overlaps with a
full one. Since 2026-12-24 the two chunks of a pair also run in series on the GPU (docs/design.md, "The two prefill chunks
in series on the GPU"), and deep off-grid hits count their chunks from the hit (above). The table has not been measured
again as a whole with any of these; only its last step at 20 GB was checked, with single hits.

**What the 20 GB entry misses** (2026-12-24, both Macs, one hit at a time, a full 20 GB cache, counted every 3 ms). The
sweeps behind the table sampled every 0.25 s. Hits of 16K inside the envelope lowered the counted available bytes by more
than their price, although less memory was really taken (the fall of `T`, defined below):

| cached + new | charged beyond the cache | counted fall, host-a / host-b | really taken, host-a / host-b |
|---|---:|---:|---:|
| 80,640 + 16,174 | 4.90 | 5.68 / 2.90 | 3.82 / 4.03 |
| 96,768 + 15,898 | 4.97 | 4.99 / 5.17 | 3.48 / 3.49 |
| 112,640 + 16,384 | 5.03 | 5.76 / 5.90 | 3.99 / 3.66 |

The difference is file cache that the kernel moved to its active queue, which the counted bytes leave out. It is not the
work of the newest chunk cuts: with the ones before them 80,640 + 16,172 lowered the figure by 5.67 GB on host-b, with 2.79
really taken. One hit with those earlier cuts, 112,896 + 16,190, lowered it by 28.56 GB on host-a, with 2.62 really taken,
when the kernel re-sorted its file cache at once. No price covers that.

The entry stays at 4.5. With a full cache the last hit of the table is admitted from 25.03 GB of budget and its counted fall
needs 25.90: with a budget between the two, a band 0.9 GB wide, the counted figure can end up to 0.9 GB below the floor
(15.1 GB at the default 16), though at most 4.0 GB is really taken. An entry that covers the fall (6.3) would refuse such
requests with 413 in the lowest 0.4 GB of the band, where the 12 GB limit does not fit either, and would make requests
wait that join a running one today. The other limits were not checked again inside the envelope.

**Hits past the envelope** (`serve.rs` `DEEP_GROWTH` to `DEEP_END`; "Prompts up to 1M tokens", below, has the later entries). A
text hit whose prompt is longer than 131,072 tokens, that computes at most 16,512 rows with its replay and ends at most at
position 266,240, is charged as above with a growth of its own, wherever that was measured, and judged by the *steady* part of
the available memory. Such a request comes after so many reads of the Engram tables that the kernel holds tens of GB of file
cache on its active queue, which the counted available bytes leave out, and it can move tens of GB more there within a second.
Shorter prompts keep the counted bytes and the prices those were measured with.

| rows up to | new rows | 20 GB | 12 GB | 8 GB | 4 GB | measured maximum (4 GB) |
|---|---|---|---|---|---|---|
| 704 | 576 | – | – | – | 2.4 | 1.83 |
| 2,176 | 2,048 | – | – | – | 3.0 | 2.41 |
| 16,512 | 16,384 | – | – | – | 6.0 | 5.17 |

Measured on 2026-12-24, one hit at a time and groups of three (two at once, the third queued), with ends to position 266,240
in every step on both Macs. These entries are for 4 GB only. At 20 GB two hits of 16K took up to 2.99 GB, but they end at
161,382 at most; 12 and 8 GB were not measured.

The last step is not split at 8,192 new rows: its entry comes from a group of hits of that size, so a smaller step would cost
the same.
An entry is max(1.15 g, g + 0.5 GB), rounded up to 0.1 GB, and no step's here is below the one before. `g` is the largest fall
over the step's requests at that limit on either Mac, from the idle sample before the admission to the insert at the end,
less the cache's refill: of `T`, the free, speculative, purgeable and reusable memory and the whole file cache, or of `T`
and a quarter of the process memory on the queues, whichever fell more. Moving file cache between the queues changes neither.

The steady bytes of an idle sample are `T` and that quarter less the floor (`floor_gb`), at most the counted bytes, and 0 when
less file cache than the floor is on the inactive queue (`leo-rank` `steady.rs`, which says what that protects and what it
does not). For them each rank runs `vm_stat` at every idle sample, about once a second while the server is idle, also
without any entry. The
lower of the two Macs counts. At 0, or when no entry fits, such a hit has the price of its prompt cold, and the fallback,
which exists at 20 GB only (the next section). Requests at once share the largest growth of those that still prefill.
What requests that ended since the last idle sample inserted into the prefix tier is charged beside an entry too, up to the
tier's room and spill: it can make a request wait, but is not in the decision to answer 413.

While the counted budget is short, the ranks move file cache to the inactive queue themselves ("Warm Engram tables",
above). That raises the counted bytes and never lifts the steady ones above `T` and that quarter less the floor. The kernel
can still move it back, which is why these hits are judged by the steady bytes.

**The cells that set the entries, and how to repeat them.** At 4 GB, larger fall beyond the refill on either Mac (2026-12-24,
natural text):

| step | cell | growth |
|---|---|---:|
| 704 | 262,016 cached + 576 new | 1.83 |
| 2,176 | 262,016 + 2,036 | 2.41 |
| 16,512 | two at once at 161,280 + 8,153 and + 8,133, a third at 129,024 + 8,187 queued behind them | 5.17 |

Set `floor_gb = 24` ("The floor", above), the floor these cells were measured with. Build with one line of `leo-rank`
changed, for the measurement only: `MLX_CACHE_LIMIT` 4,000,000,000 (`rank.rs`), so that every request runs at 4 GB. The
server admits the hits by their entries; to measure a size anew, raise its entry first. Then, on the lock host, with nothing
else running (about four minutes, an estimate):

```sh
CARGO_BUILD_JOBS=6 cargo build --release --locked -p leo && tools/link-aliases.sh target/release
leoctl acquire --hosts all --timed exclusive --shm attach --timeout 900 --duration 300 -- \
  env TOKENIZER=<tokenizer.json> CLIENT_PY=<a python with tokenizers> \
  bash tools/mem-session.sh deep "$PWD" <ssh alias of host-a>
```

This `deep` phase has not been run on the two Macs yet: the figures here come from an earlier harness with the same requests
to within a few tokens. `report.md` in the session directory ends with the growth per request ("Growth beyond the cache's
refill"), from counts every 3 ms: these chunks take over 3 GB in the first 0.9 s. It also has the lowest counted figure and
the compressor's growth; a run in which that figure falls below 24 GB or the compressor grows by over 1 GB is no basis for an
entry.

**What the tools do not repeat** (measured once, 2026-12-24):

- The drop from a verified full 20 GB cache to the 4 GB limit: 8,192 new tokens at 129,024 and 16,218 at 161,280 never took
  the counted figure below its value before the request, on either Mac. The trim gave back 16.0 GB, 91 to 99 % of it counted
  as available again at the next idle sample.
- The first request of a new process, 249,728 tokens restored from the SSD tier and 16,371 new: 4.06 GB beyond the refill.
- Over all 24 cells and groups of that session the lowest counted figure was 51.9 GB on host-a and 46.0 GB on host-b, with
  no swap-out and no growth of the compressor.

Not covered: hits with images, a text of random token ids, and a Mac on which other programs hold much memory.

A change of the prefill's shape (chunk, chunks and halves in flight, lag, the order of two chunks' halves and which of them
wait on the GPU, the half on which a chunk starts its Engram reads, slices, the pieces a hit's replay and suffix are cut
into) voids the entries: tests in `leo-model` (`prefill/mod.rs`) and `leo-engine` (`sched.rs`) pin it.

**Fallback.** An image prompt of more than 131,072 tokens, a request whose prompt and `max_tokens` together pass the context
(`/v1/completions` does not check that), and any ledger without a calibration (decode modes other than `d5`) are priced at the
20 GB limit with no trim: 23 GB fixed plus 22 KB per row and the KV (on at least 131,073 rows for a prompt past 131,072
tokens, up to about 2.9 GB above the plain formula for a deep hit), with all of the prefix tier's room charged. Text prompts
past 131,072 tokens have this price beside the measured ones, so nothing that it accepts is refused. A third request at once
must fit both pricings, unless the measured ones add up ("Prompts up to 1M tokens", below). A batched prefill pass is charged
at least the growth of its summed cold rows and 3 GB beyond the cache; prompts of more than 131,072 tokens take no part in one.

**The refusal text** names the tokens the prefix cache gives, the rows computed, the parts of the price and the shortage:
`(4.0 buffer cache, 9.4 prefill, 0.4 KV, 0.2 prefix blocks)` for a measured price, `(23.0 fixed, 2.9 for 131073 rows, 0.4
KV, 4.2 prefix room; this size has not been measured)` for the fallback. For a size that has an entry the last words say
instead that the measured price does not fit either. "Of steadily available memory" says that the steady bytes decided. All of
these figures are of the last sample. The end of the text says what retrying can do:

- `it waited N s for memory`: the shortage did not pass in time. Retry later, or shorten the request.
- `it would not fit with nothing else running, all caches empty and no memory used by other programs either`: retrying
  cannot help.
- `it also exceeds the model's context`: retrying cannot help.
- `retry later if memory frees`: it was refused without waiting (`wait_s = 0`).

**The cold limit** (`max_prompt_tokens`, the `X-Leo-Max-Prompt-Tokens` header, the 413 text) is the longest text prompt that
fits at the best level, at most the context.

**The prefix tier is charged per request.** The tier (`--prefix-mem-gib`, default 4 GiB, memory per rank) holds host
blocks of 4,096 tokens, 3.65 MB per rank. Inside the envelope a request is charged `min(inserts, room)`: `inserts` sums
`ceil(prompt / 4096) × 1.25 × block bytes` over the running requests and this one, and the room is the budget less the
occupancy, the larger over the ranks, plus, with an SSD tier, its spill allowance (1 GiB per rank). Measured 2026-12-14:
a cold 40,632-token request left 36.1 MB in the tier.

**Admission under pressure** (2026-12-14, 24 GB floor, 20 GB limit, SSD tier off; a ballast, `tools/mem-ballast.py`, held the lock
host's raw available down; the build before the last admission-rule fixes, none of which changes what these runs did).
The ranks' `admission memory` log line gives the need and the budget; GB:

| Request | raw available before (rank 1) | needed | usable | result | TTFT | lowest raw during (rank 1 / rank 0) |
|---|---:|---:|---:|---|---:|---|
| 40,632 miss, warm cache | 29.05 | 24.67 | 25.08 | admitted, 20 GB limit | 13.7 s | 27.87 / 35.84 |
| 41,144 (40,576 cached) hit | 29.97 | 21.37 | 25.99 | admitted | 0.64 s | 29.66 / 37.21 |
| 200,000 (beyond the envelope) | 29.66 | 32.2 | 25.7 | 413, cold limit 131,072 | – | – |
| 40,632 miss, 0.4 GB less raw | 28.94 | 24.67 | 25.02 | admitted | 15.4 s | 25.58 / 35.30 |
| 40,632 miss, 2.5 GB less raw | 26.56 | 24.7 | 22.7 | 413, cold limit 2,048 | – | – |

With a warm 20 GB cache the refusal boundary of a 40,632-token prompt was about 28.7 GB of raw available; at a 16 GB floor
the same formula gives 20.7 (not measured). The 24 GB floor held on both Macs in every run.

**Limits that remain.**

- The pricing of each level comes from builds with a static limit. The path the engine uses, a limit lowered by a tick on a
  running rank, was measured for the drop from 20 to 4 GB only (above, 2026-12-24).
- File cache that a prefill's Engram reads fill is not priced (10.6 GB on host-b in the first 128K prefill, 22 to 33 GB read
  from the SSD for one long prompt).
- The SSD tier is charged from the store's code, not measured: the sessions ran it off.
- With a full or disabled prefix tier, a warm prompt of more than 2,048 uncached rows is charged up to about 1.45 GB
  more than the fallback pricing would.
- Measured: `d5`, prompts up to 131,072 rows (longer ones: the next section), natural text, one request and two at
  once; 2K prompts at the 20 GB limit
  only (the lower limits take the larger steps' values).

### Prompts up to 1M tokens

Text prompts of 131,073 to 1,048,576 tokens, cached or not, have measured prices since 2026-12-25. An uncached prompt of 1M
tokens needs 33.4 GB of available memory on each Mac instead of 70.0, and takes about 6 minutes to read.

Measured that day on the two Macs, unthrottled, natural text (source code and documentation), the default `d5`, MLX counted
every 1 ms and the whole Mac every 2 ms. 61 requests and groups; one had a gap in its counts and is not used here. There was no
swap-out, and the final digests of both ranks were equal in every launch. 44 questions about facts planted between token 65 and
token 1,038,835, asked at up to 1,046,996 tokens, were all answered right. A later session that day has the times and the memory
with today's index scorer ("Measured again" and "Time", below).

**What it needs** (available memory on each Mac, GB, at the 16 GB floor with images off, an empty MLX cache and an empty prefix
tier; computed from the prices). With images on add 6.5; with a floor of 24 GB, 8. A full MLX cache of 20 GB changes nothing
where the request can wait for the trim ("When memory is short", below).

| Prompt of 1M tokens | one before | one now | eight before | eight now, 4 GB limit | eight now, 20 GB limit |
|---|---:|---:|---:|---:|---:|
| uncached | 70.0 | **33.4** | – | – | – |
| up to 576 new tokens, the rest cached | 49.8 | **27.4** | 71.8 | **49.6** | 65.6 |
| up to 2,048 new | 49.8 | **29.4** | 71.8 | **51.6** | 67.2 |
| more new | 49.8 | **33.4** | 71.8 | **55.6** | 67.2 |

Eight streams have the 4 GB figure only where the engine runs at that limit: when the first of them was uncached, or did not
fit at 20 GB. A mostly cached one that starts with about 49 GB or more available runs at 20 GB, and the limit cannot change until
the engine is idle.

**The prices** (`serve.rs` `DEEP_GROWTH`), GB beyond the cache limit, by the rows a prefill computes (new tokens and, on a hit, the
128 replayed ones) and the position it ends at:

| rows up to | ends up to | 20 GB | 4 GB | largest growth measured, 20 / 4 GB |
|---|---|---:|---:|---|
| any number, uncached too | 552,960 | 6.3 | 6.9 | 5.43: 291,383 tokens uncached / 5.95: 487,424 cached + 65,520 new |
| 704 | 1,048,576 | 3.2 | 3.2 | 2.70 / 2.64: 1,046,400 + 576 |
| 2,176 | 1,048,576 | 6.6 | 5.2 | 5.66: 1,046,400 + 2,047 / 4.50: 1,044,480 + 2,036 |
| any number, uncached too | 1,048,576 | 8.8 | 9.2 | 7.59 / 7.93: 1,028,096 + 16,370 and 999,424 + 16,360 at once, a third queued |

- **The smallest entry that covers a request is its price,** the three for hits to 266,240 above included. The rule is the same:
  max(1.15 g, g + 0.5 GB), rounded up to 0.1 GB, on the growths as recorded. `g` contains the KV, and the prefix blocks where
  they were inserted before the peak (those of the four longest prefills came after it). Both are charged again: that is margin
  on purpose. Entry and KV together stayed 1.3 GB or more above every request as recorded, and 0.7 GB with the starts corrected
  ("Measured again", below).
- **An uncached prompt starts at the 4 GB limit** where that fits, judged by the counted bytes. The fallback at 20 GB is its last
  choice: it reserves 49 to 54 GB and would hold 20 GB of cache for 6 minutes. Over the same stretch it took at most 1.6 %
  longer at 4 GB than at 20 (measured with the slower scorer).
- **A hit** tries the fallback at 20 GB first, as before, then its own entry at 4 GB, on the steady bytes, then the entry of the
  same prompt uncached, on the counted ones. A cached prompt is therefore never refused where the same one uncached is accepted;
  hits took 8.2 GB at most, as recorded.
- **The 20 GB entries only price what joins an engine that runs at 20 GB.** A hit that started there by such an entry could be
  left without a price when it restores less than planned.
- **Images** past 131,072 tokens keep the fallback. Such a prompt cannot join an engine that runs at 4 GB: it waits until the
  engine is idle.
**An uncached long prompt runs at 4 GB until the server is idle again,** and so does everything that joins it. What that costs:

- The prefills of those requests refill a cache of 4 GB instead of 20: a 40K prompt took 15.9 s instead of 14.9 (cold, one run
  each, 2026-12-14). The first long prompt after that fills the 20 GB again.
- Some requests wait that used to run beside it at 20 GB. Example: 30 GB above the floor, a full 20 GB cache and a full prefix
  tier. An uncached prompt of 140K runs; a hit of 1M with 2,000 new tokens ran beside it before and now waits for it.

**Memory by position,** one uncached prompt, the larger of both Macs, GB beyond the cache's refill, corrected for what other
programs gave back meanwhile. The 4 GB figures and the seconds are from the later session. The 20 GB ones are from the earlier
ones, with a start that was 1 to 2 GB too low ("Measured again", below), so they are that much too low; their second half
continues a prompt whose first 540,672 tokens came from the SSD tier.

| Prompt up to | growth, 20 GB limit | growth, 4 GB limit | seconds since the start (4 GB) |
|---:|---:|---:|---:|
| 131,072 | 2.65 | 4.68 | 35 |
| 262,144 | 3.91 | 4.68 | 72 |
| 393,216 | 4.38 | 6.11 | 111 |
| 524,288 | 5.40 | 6.22 | 154 |
| 655,360 | 4.81 | 6.82 | 198 |
| 786,432 | 5.04 | 7.80 | 246 |
| 917,504 | 5.19 | 7.89 | 296 |
| 1,046,517 | 7.24 | 8.88 | 349 |

- **The last step is the short last chunk.** Near 1M a last chunk of fewer rows than its position divided by 512 takes another
  path through the attention, with up to 2.15 GB of scratch per call. The measured prompts end in one on purpose.
- **At least 40.3 GB stayed available at 4 GB, 32.4 GB at 20 GB.**

**Measured again** later that day with the faster index scorer ("Time", below), at both limits: 32 requests and groups, all ten
questions about planted facts answered right, both ranks equal, no swap-out. The prices stay as they are:

| rows up to | ends up to | price, 20 / 4 GB | largest growth recorded, 20 / 4 GB |
|---|---|---:|---:|
| 704 | 266,240 | – / 2.4 | – / 1.80 |
| 2,176 | 266,240 | – / 3.0 | – / 1.99 |
| 16,512 | 266,240 | – / 6.0 | – / 4.13 |
| any number | 552,960 | 6.3 / 6.9 | 4.62 / 5.73 |
| 704 | 1,048,576 | 3.2 / 3.2 | 2.49 / 2.47 |
| 2,176 | 1,048,576 | 6.6 / 5.2 | 4.77 / 4.55 |
| any number | 1,048,576 | 8.8 / 9.2 | 8.17 / 8.88 |

- **The scorer hardly changes the counted growth of hits:** by +0.03 GB at 20 GB and +0.01 at 4 GB (median of 16 pairs each, one
  session against another, where single pairs differ by some tenths). MLX's active peak of short hits near 1M (576 and 581 new
  rows) rises by 0.36 to 0.45 GB, for the prepared keys.

**The first long prompt of each launch that day but one was counted from a start 0.6 to 2.0 GB too low.** The measuring build
makes and frees two test arrays of 512 MB just before, and their pages were still wired at the idle sample. The later session's
first launch, the uncached 1M prompt at 4 GB, started clean: there the pages had come back before the sample. The corrected
figures are estimates, uncertain by about −0.3 to +0.5 GB: the correction is the wired memory outside MLX at the starting count,
less its median 8 to 60 s into the prefill. GB, the larger of both Macs; "left" is the entry and the KV less the corrected growth:

| Prefilled | limit | recorded | corrected | entry | entry + KV | left |
|---|---:|---:|---:|---:|---:|---:|
| 291,382 uncached | 20 | 5.43 | 6.43 | 6.3 | 7.13 | **0.70** |
| 554,039 uncached | 20 | 5.41 | 7.43 | 8.8 | 10.2 | 2.8 |
| 1,046,517 uncached, slower scorer | 4 | 6.95 | 8.21 | 9.2 | 11.8 | 3.6 |
| 540,672 cached + 505,845 | 20 | 7.24 | 8.22 | 8.8 | 11.4 | 3.1 |
| 983,040 cached + 63,477, later session | 20 | 7.88 | 8.75 to 8.85 | 8.8 | 11.4 | 2.5 |
| 1,046,517 uncached, later session | 4 | 8.88 | not needed | 9.2 | 11.8 | 2.9 |

Three launches began with a hit near 1M: 2.7 instead of 2.1, where entry and KV are 5.8.

The prices stay, although the rule on the later session's figures alone would give 9.4 / 10.3 for the last entry and 5.3 for
2,176 rows at 4 GB. The growth already contains the KV, and the server charges that on top: 160 MB + 2,300 B for each token of
the request's own length. That leaves at least the margin the rule asks for, except in two cases, both uncached prompts at 20
GB. In GB:

| | 291,382 tokens | just below 552,960 tokens |
|---|---:|---:|
| entry + KV | 6.3 + 0.83 = 7.13 | 6.3 + 1.43 = 7.73 |
| corrected growth | 6.43 | 7.43: not measured, taken from the prompt of 554,039, which has the next entry |
| left | 0.70 | 0.3 |
| the margin the rule asks for | 0.96 | 1.1 |
| left at the upper end of the uncertainty | 0.20 | −0.2 |
| corrected growth without the allowance for other programs | 3.92 | 5.10 |
| prefix blocks, charged on top only while the tier has room | 0.33 | 0.6 |

- **Both rest on the wrong start of a launch's first request,** not on the faster scorer.
- **They are accepted.** The 0.2 GB would come out of the floor, and higher entries would delay requests that fit. An uncached prompt
  runs at 20 GB only beside requests that already run there, or as the last choice.
- **What would settle it:** one uncached prompt of about 550,000 tokens at 20 GB, counted from a clean start.

**KV.** One sequence of 1M tokens held 1.99 GB while it decoded, 1,899 B per token: 891 B of rows, and buffers that grow in two
copies.

- **The price is 160 MB + 2,300 B per token** from 228,572 tokens on, before 3,000 B. It covers both buffers of every slot, a third
  copy of the largest one while they grow, and what the last chunk leaves (at most 157.6 MB + 2,300 B, computed for every length;
  a test in `leo-model` `cache.rs` holds the growth rule to it).
- **Prompts up to 131,072 tokens keep 3,000 B per token, however large `max_tokens` is.** Nothing about their prices changed. A
  longer prompt keeps it too where prompt and `max_tokens` together pass the context, since `/v1/completions` does not stop such
  an output there.
- **Short streams hold more than their price,** as before: up to 0.14 GB each, most at about 4,100 tokens, none from 118,000 on. The
  price stays, because the margin of their prefill's entry covers it (an uncached prompt of 16,384 tokens took 3.8 GB in all,
  where 6.6 are charged at 4 GB), and a higher one would refuse requests that run today. Sets of three or more that only fit by
  the measured prices get at least 3 GB of growth for it (below).

**Several at once.** Two share the largest growth of those that prefill, as before. More also have to fit the fallback, unless one of
them has more than 131,072 tokens and all that still prefill have an entry: then up to nine add up by the measured prices, at the 4
and at the 20 GB limit,

```text
need = limit + max(largest growth of those that still prefill, 3 GB) + KV of all + their prefix blocks, up to the tier's room and spill
```

The 3 GB are for the short streams above: their unpriced KV is at most 1.1 GB in eight.

| Beyond the limit, GB | used | price without blocks |
|---|---:|---:|
| 4 GB: eight of 1M decode, a ninth reads 16,373 new tokens | 22.5 | 32.3 |
| 4 GB: three of 1M decode, 140,001 tokens uncached | 10.3 | 15.0 |
| 20 GB: eight of 262,144 decode, a ninth reads 16,369 new tokens | 8.1 | 13.2 |

A tenth request also has to fit the fallback.

**Time.** Reading 1M uncached tokens takes 349 s (1,046,517 tokens, 4 GB limit, one run, host-a). It took 709 s earlier that day:
past 262,144 compressed rows the index selection of the four full-scan layers went to a scorer that is six to eight times slower,
in one layer from position 262,144 on, in the other three from 524,288 on (docs/kernels-prefill.md, "Past 262,144 visible keys").

| Position | seconds per 16,384 tokens | before |
|---:|---:|---:|
| up to 262,144 | 4.5 (4.1 to 4.8) | 4.5 (4.2 to 4.8) |
| to 524,288 | 5.1 (4.8 to 5.3) | 7.3 (6.3 to 8.2) |
| to 786,432 | 5.8 (5.3 to 6.1) | 14.3 (12.3 to 16.3) |
| to 1M | 6.5 (6.2 to 6.9) | 18.2 (16.5 to 20.0) |

The time per slice now grows evenly, by 0.7 s for each 262,144 tokens of position.

**Decoding by depth,** one stream, T 1.0, top_p 1.0, thinking on, 256 tokens, one sample each:

| Depth | ms per cycle, median | tokens/s |
|---:|---:|---:|
| 17,004 | 16.6 | 125 |
| 131,687 | 18.5 | 125 |
| 524,893 | 23.8 | 113 |
| 787,032 | 30.2 | 109 |
| 1,046,991 | 32.0 to 32.3 | 90 to 102 |

Four streams at 1M took 57 ms per cycle, eight to nine 85.

**What a 1M prompt does to others:**

- **Streams that decode nearly stop.** They get one cycle of 2 to 3 tokens between two chunks of the long prompt. Alone, a chunk
  takes about 1.1 s up to position 262,144, 1.3 s up to 524,288, 1.4 s up to 786,432 and 1.6 s up to 1M (a quarter of the times
  above). So for 6 minutes or more they run at about 3 down to 1 tokens/s (computed). Beside decoding streams, chunks were only
  timed with the slower scorer: 5.2 to 5.8 s at 1M, where they took about 5 s alone.
- **A request that arrives meanwhile waits:** prompts are read one after the other, in order. Only a negative `priority` goes ahead.
- **Idle memory of other programs gets compressed,** 0.7 to 3.0 GB of it in the uncached prompts. It is slower on first use, and it
  came back only in part within two minutes.
- **The counted available memory falls much further than what is taken:** by up to 57 GB, though the prompt and its cache take 11
  to 27. Once free memory is used up the kernel levels its two queues, and the count ends at about half of file cache and process
  memory together.
- **The Engram tables:** an uncached prompt read 22 to 33 GB of them from the SSD. They stay in memory as file cache.

**The request itself.** A body may have 8,454,144 bytes (8 for each token of the context and 64 KiB; 413 beyond), on both
endpoints. Text needs 2.8 to 4.2 bytes per token, Chinese and Russian 6 to 7. A client that escapes everything but ASCII
(`\uXXXX`, the default of Python's `json.dumps`) can need more than 8 there: send UTF-8. With images the limit stays 2 MiB.

- **Cost, on rank 0 alone** (one Mac, 2026-12-25, three runs each, the HTTP server with the real tokenizer and no engine in a
  process of its own: the time from connecting to the answer, and the rise of the process's largest footprint): 1M tokens of text
  took 0.63 to 0.75 s and 0.4 GB to read, parse and tokenize; as token ids 0.02 s. The worst bodies found took 4.0 s and 2.2 GB
  (8 MB of single characters, 6.6M tokens, refused afterwards) or 0.9 GB (8 MB of small JSON numbers). MLX does not hold this
  memory and no price covers it: it comes out of the floor.
- **One body over 2 MiB at a time** is read, parsed and tokenized; the next one waits after its first 2 MiB, for as long as it
  takes. From its turn on the rest has to arrive within 15 s (408). Shorter requests are not held up, with images on either: a
  body that waits has no upload slot. Nothing of this runs on the engine's thread.

**The cells, and how to repeat them.** Every valid request and group past 131,072 tokens of the earlier sessions is in
`crates/leo-rank/src/long_prompts.rs`, whose tests hold
the entries to them. The ones that decide are an uncached prompt whose last chunk is short (1,046,518 tokens: 2,037 rows) and the
hits in the table of prices. To repeat them build as for the hits above (one build with `MLX_CACHE_LIMIT` at 4 GB, one unchanged
for 20 GB) and give `tools/mem-session.sh` the prompts in a phase of its own: reading 1M uncached tokens takes 6 minutes of the
lease. The curve needs one such prompt: `--mem-trace` says when each chunk ran, `tools/mem-sample.py --fast` counts meanwhile.
Take the idle sample only once a measuring build's own test arrays have been given back (above, "Measured again").

**Not covered:**

- images past 131,072 tokens, 12 and 8 GB limits, more than nine at once, a throttled prefill
- two uncached long prompts at once: priced as one prefill, since prompts are read one after the other, but not measured
- a stream that decodes across a growth step of its buffers: priced, not measured
- at 20 GB, a prompt read from 0 to 1M in one piece, and more than three at once deeper than 264,126
- a text of random token ids, and a Mac on which other programs hold much memory
- what other programs take during those 6 minutes: the sample is from before, and only the floor covers that

### When memory is short

A request that does not fit even alone waits for up to `[memory] wait_s` (default 60 s) while the server frees what it
holds itself. Only then is it refused. What fits does not change: the prices, the floor and the counting rule are those
above. docs/design.md section 4, "Waiting for memory", has the rules; this is what they do on the Macs.

- **Why a full cache matters.** The MLX cache holds up to 20 GB after long prompts. A lowered limit gets no credit for
  what it would release, so without a trim no lower limit helps a warm server. On 2026-12-20 a server with nothing else
  running refused a prompt of 107,778 tokens that way: host-b counted 28.6 GB, and the cache held 20.
- **What the server frees, in this order,** and only while no request runs: the Engram tables' cached pages ("Warm
  Engram tables", above), then the MLX cache on both ranks. The cache is cut to the largest limit of the ladder at which
  the request fits once all released pages are counted. When not even 4 GB is enough, it is left alone.
- **What a trim costs:** later prompts fill the cache again. A 40K prompt took up to about 3 s longer with an empty cache
  than with a warm one (13.8–16.6 s in four runs against 13.8 in one, 2026-12-14).
- **How long the pages take to count again.** On the two Macs (2026-12-25) a trim released 8.0 GB per Mac in 18 to 39 ms.
  The sample 1 ms later counted 1.2 to 1.5 GB of it, and about 90 % was counted after 0.2 s (host-b, read every 0.13 s).
  In a test on one Mac it had taken 19–22 s, and more than 60 s in two runs (2026-12-14). The server reads the memory
  again every second and starts the request when it fits. Trims are at least 5 s apart.
- **Served on the two Macs** (2026-12-25, unthrottled, text only, `floor_gb = 57` to make the shortage, a full 20 GB cache,
  nothing else running, one request each):

  | request | needed / usable at 20 GB | build before | this build |
  |---|---|---|---|
  | 38,048 tokens, `max_tokens` 900,000 | 27.4 / 26.9–27.0 GB | 413 at once | cache cut to 12 GB, started after 0.05 s |
  | 45,765 tokens, 16,384 of them cached, `max_tokens` 1,000,000 | 27.7 / 26.6 GB | not run | cut to 12 GB, started after 1.1 s |

  The first one fitted on the sample right after the trim, with 0.2 GB to spare. The second one had to wait for the next.
- **Requests that fit pass the one that waits.** While others run no memory is read. After half of `wait_s` without a
  reading, the requests behind the waiting one are held until the engine was idle once. A stream that runs longer than
  `wait_s` still costs the waiting request its 413.
- **Refused at once:** a request longer than the context, or too large for the Mac's memory less the weights and the
  floor. Memory of other programs does not count against it, since they can end.
- **An image request that waits** keeps one of the four places for image files if some of its images are not in the
  vision cache. With all four taken, new image requests get a 503.
- **In rank 0's log:** `waiting for memory` (`id`, `prompt`, `cached`, `need` and `budget` in bytes, `running`: how many
  others run), `trimming the MLX cache for a request` (`from`, `to`), and `waited for memory` (`id`, `outcome`,
  `waited_ms`). The outcome is `accepted`, `refused`, `client gone`, `cancelled` or `image rows needed` (the server
  encodes the images and submits the request again). Both ranks log `MLX cache trimmed` (`before`, `after`, `ms`).
  `admission` at the launch has `memory_wait_s` and `most_bytes`, the most memory a sample can ever count.
  `restored less than planned: queued again` (`id`, `cached`, `plan`) is a request that went back to the queue after its
  restore.

### Several requests in flight

One `leoctl acquire` session on the lock host checks the interleaved engine (section 6, "Several requests in
flight") on the two Macs: `tools/concurrency-session.sh` (about 30–45 min, an estimate; less when this build's bench
references are already recorded). It needs a resident segment and its HTTP port (`PORT`, default 18090) free on both
Macs. A registered cooperative `leoctl serve` may stay: `acquire` preempts it, and the session serves on its own port
beside the service's front. Before it, on the lock host, in the worktree:

```sh
CARGO_BUILD_JOBS=6 cargo build --release --workspace && tools/check.sh
cargo test --release -p leo-rank --test http_e2e --no-run      # the client the session runs
bash tools/concurrency-session.sh --dry-run "$PWD" <other host's ssh alias>   # prints every command, runs nothing
leoctl acquire --hosts all --timed exclusive --shm attach --timeout 3600 --duration 3600 -- \
  bash tools/concurrency-session.sh "$PWD" <other host's ssh alias>
```

`MAX_SEQ` (default 6) is the session's `[serve] max_sequences`, `GRACE` (default 3) the drain launch's `--drain-grace`,
`PORT` its HTTP port; `TB=<http_e2e test binary>` skips the cargo lookup. The session (the script's header has the
details):
- edits the deployed leo.toml (`max_sequences`, the port, and `dspark_batch_from` and `prefill_batch_from` both at
  `MAX_SEQ + 1`, which keeps the d5 phases strictly time-sliced, so their concurrent answers stay exact against bench),
  and restores and syncs it again at exit;
- applies the ClickHouse schema **before** `leoctl sync` copies the new binaries, and stops if that fails;
- records the bench references of this build, reused from `<state>/runs/concurrency-refs/<build id>/` when recorded;
- serves d5 with the prefix cache off, then plain, then d5 with the cache on, each with the `http_e2e` client tests
  (exactness, speed alone and concurrent, cancel under load, prefix hits, and a SIGUSR1 drain that must end both ranks
  with exit 0 and a logged prefix flush);
- reports with `tools/concurrency-report.py` (`summary.md`, exit 1 when a gate fails). Gates: every exactness check; the
  drain; single-stream speed at least 0.98× this session's bench of the same build on the same prompts; TTFT alone at
  16K ≤ 7.48 s and 128K ≤ 62.7 s (docs/design.md section 1, item 3); ≥ 24 GB available on both Macs.

Output: `<state>/runs/<stamp>-concurrency-session/` (`steps.txt`, `summary.md`, `client.jsonl`, `runs.txt`,
`phases.jsonl`, `mem-{a,b}.jsonl`, `clickhouse-requests.jsonl`, and each phase's client, serve and bench output).
Nothing is killed by pattern: each launch stops by SIGTERM to its recorded `leoctl serve` PID (or the drain), and the
samplers stop by their recorded PIDs.

Result (2026-12-04, before plain requests batched and with DSpark time-sliced): served == bench 18/18 with one client
(d5), 26/26 at 4 clients (d5 and plain) and 26/26 at 6 (d5); hits on a shared 16K prefix equal the cold answers, 4/4;
the survivors of a cancel under load equal bench; the drain with a 3 s grace completed one stream, gave three the
shutdown error at 3.1 s, refused a new connection and ended both ranks with exit 0. Time-sliced, the aggregate stays
flat with the number of streams (code 104.7 tok/s at 1, 106.5 at 6) and each stream gets about 1/N of it.

### Priority lane and four-stream throughput (2026-12-20)

One `leoctl acquire` session under an exclusive whole-cluster lease, `leoctl serve -- --prefix-ssd-gib 0` on the
resident segment, `[serve]` at its defaults (`max_sequences=4 priority_slots=1`), no other client, throttle none before
and after. Build and config were identical on both Macs; the build is not the one of the 2026-12-19 reference pairs.

**Priority lane.** *Probe:* a cold chat prompt of about 10,000 tokens, `max_tokens` 1, `reasoning_effort` `none`,
`top_logprobs` 20, streamed. *Load:* four thinking streams (`reasoning_effort` high, T 1.0, `top_p` 0.95, `max_tokens`
12,000), all in decode at every probe's arrival and end. tok/s are the four streams' aggregate in the 15 s before,
during and 15 s after a probe. NP = no priority (cancelled by the client after 20 s), P = `priority: -1`:

| Order | Probe | TTFT s | Total s | Streams tok/s before / during / after | Result |
|---|---|---|---|---|---|
| 1 | NP | none | 20.06 (cancelled) | 202 / 202 / 202 | queued, not admitted |
| 2 | P | 5.28 | 5.31 | 202 / 1.1 / 210 | within both bars |
| 3 | P | 5.53 | 5.56 | 211 / 1.4 / 208 | within the first bar, over the strict bar |
| 4 | NP | none | 20.04 (cancelled) | 208 / 218 / 207 | queued, not admitted |

Idle, three no-priority probes took 5.67, 5.25 and 5.36 s (median 5.356 s, spread 8.0 %: a noisy baseline). The bars
were fixed beforehand: idle median + max(0.10 s, 5 %) = 5.624 s, and strictly + 0.05 s = 5.406 s. Two priority probes
show that the lane's cost stayed within a few percent of an idle prompt, not a difference of tens of milliseconds.
`queue_ms` was 20.2 and 19.4 ms.

**Four-stream thinking throughput**, in the same launch after the priority load: the 2026-12-19 short pool (sets W, then
B, C, B and C again; thinking mode, temperature 1.0, `top_p` 0.95, fixed seeds, `max_tokens` 2048, W 128; one burst of
four prompts released together). Steady window, aggregate and the reference (accepted pair 1, arm U) are defined in
docs/design.md, "Four-stream reference run (2026-12-19)".

| Burst | Steady aggregate tok/s | Window s | Tick (median cycle gap) ms | 2026-12-19 pair 1, arm U (state P / state Wm) |
|---|---|---|---|---|
| B | 215.4 | 30.7 | 41.7 | 215.3 / 226.6 |
| C | 208.0 | 34.3 | 41.4 | 210.0 / 220.3 |
| B again | 212.4 | 31.1 | 40.6 | |
| C again | 205.2 | 34.5 | 36.5 | |

Every burst was four-way in all 200 ms bins of its window (share 1.000) with no inter-token gap above 115 ms inside its
steady window (the two repeats have gaps of 384 and 447 ms outside their windows), and rank 0 and rank 1 sequence
digests were equal for all 31 sequences of the launch. The comparison is to state P, **not like for like**: the
2026-12-19 record reset the Engram tables to zero residency and ran W then a discarded A burst before B and C; this
launch did not reset and ran the priority load (Engram tables 62.2 GB resident on host-b and 69.7 GB on host-a
afterwards), then W. The first B and C are numerically within about 1 % of state P under unmatched residency and build,
which is not evidence either way about a regression. The repeats are 6-7 % below state Wm, also unmatched: the record's
warm bursts faulted in 0.0 GB, while here the Engram tables gained 7.7 GB (host-b) and 7.2 GB (host-a) of resident pages
during W, B and C and a further 6.0 and 5.6 GB during the two repeats together. Available memory fell to about 35 GB on
both Macs inside the session; the record's start gates were 71.3 / 66.5 GB, here the start was 87.9 / 66.7 GB. A
virtual-machine process on the lock host used 28-30 % CPU in two 5 s samples and an unrelated process 27 % in one.

Top-k logprobs, checked the same day on the served instance, shared with other clients: chat and `/v1/completions`
(`logprobs: 20`) alike, every position had 20 alternatives in descending order with the sampled token among them and its
own logprob equal to its entry; `priority: -1` returned the same values.

### Batched serving

One `leoctl acquire` session on the lock host checks the batched engine (docs/design.md section 4) on the two
Macs: `tools/batching-session.sh` (an estimated 60-75 min), with its report `tools/batching-report.py`. Prerequisites:
a resident segment, the HTTP port (`PORT`, default 18090) free on both Macs, the workloads and the NLL text file
(`<data>/workloads/workloads.jsonl`, `batch-nll.jsonl`) identical on both Macs, and no quiet throttle for the whole
acquire window (the session reads `leoctl quiet status` live and refuses to start when a throttle is active, or when
quiet hours or a power target are configured and no off-override covers the window; it never changes `leoctl
quiet`). On the lock host, in the worktree:

```sh
CARGO_BUILD_JOBS=6 cargo build --release --workspace && tools/check.sh
export TB=$(cargo test --release -p leo-rank --test http_e2e --no-run --message-format=json \
     | jq -r 'select(.executable != null and .target.name == "http_e2e") | .executable')
bash tools/batching-session.sh --dry-run "$PWD" <other host's ssh alias>   # prints every command, runs nothing
leoctl acquire --hosts all --timed exclusive --shm attach --timeout 3600 --duration 5400 -- \
  bash tools/batching-session.sh "$PWD" <other host's ssh alias>
```

`--only cancel` (before the worktree) runs just the cancel-under-load step, for a retry (the same scope with `--timeout
900 --duration 720`); `--only dspark` and `--only prefill` run the sessions documented below. `BIN_DIR` (default
`target/release` of the worktree) holds the binaries it syncs. The session:
- sets `[serve] max_sequences = 8`, `[ports] http = PORT`, `prefill_batch_from = 9` (off) and `dspark_batch_from` per
  phase in the deployed leo.toml (`tools/concurrency-report.py set-max-sequences`, `set-http-port`;
  `tools/batching-report.py serve-keys`; the file is backed up, restored and synced again at exit);
- samples memory on both Macs (every 2 s; below 24 GB available fails the session);
- records the bench references of this build, then runs `regression`, `probe batch` (B = 1, 2, 3, 4, 6, 8) and `bench
  --nll-batch 8` and `4`;
- serves plain, then d5 with `dspark_batch_from = 9` (time-sliced), then d5 with the build's default and the prefix
  cache on, each with the `http_e2e` client: exact checks for one client and for time-sliced DSpark; for batched rows
  (`LEO_E2E_EXACT=0`) structural checks (framing, usage, a finish within the budget), with each answer's first
  divergence from bench and the mean |Δlogprob| over its common prefix recorded; the speed sweeps; cancel and preemption
  under load;
- reports with `tools/batching-report.py`: `summary.md` (exit 1 when a gate fails). Gates: every exactness check,
  batched steps or cycles in the phases meant to batch, the drain, ΔNLL per set within ±0.005 nats/token (or the d5
  intervals of docs/design.md section 1), the two ranks' `sequence ended` digests equal for every request, no desync or
  error line in either log, `regression`, and ≥ 24 GB available on both Macs. Performance numbers are reported, not
  gated.

Output: `<state>/runs/<stamp>-batching-session/` (`steps.txt`, `summary.md`, `results.tsv`, the client records per
phase, mem samples). Nothing is killed by pattern and `leoctl stop` is never run: each launch stops by SIGTERM to its
recorded PID.

**Results (2026-12-04).** Batched plain against time-sliced DSpark per stream: docs/design.md section 4, "Batched
decode". `probe batch` (decode steps only, workload prompts without padding):

| B | Step p50 / p90 (ms) | tok/s per stream | Aggregate tok/s |
|---|---|---|---|
| 1 | 11.12 / 11.44 | 90.4 | 90.4 |
| 2 | 15.62 / 15.85 | 64.5 | 129.0 |
| 3 | 22.13 / 23.08 | 45.3 | 136.0 |
| 4 | 23.82 / 23.97 | 42.6 | 170.5 |
| 6 | 28.96 / 29.89 | 34.8 | 208.7 |
| 8 | 31.81 / 32.69 | 31.9 | 255.1 |

Served batched plain at 6 streams ran at 83-85 % of the probe's per-stream rate (different prompts; prefill slices
included), 118-143 tok/s aggregate; the best aggregate was 164.5 (thinking, 8 streams).

Paired ΔNLL of batched rows against each text decoded alone (`bench --nll-batch`, 27 texts, 3,051 scored tokens). The
primer rows are 3-row batches (its three prompts) whatever B is, and pass through the d5 interval of docs/design.md
section 1 ([+0.00854, +0.01453]), not the ±0.005 gate the others are within:

| B | Set | ΔNLL (nats/token) | 95 % paired CI |
|---|---|---|---|
| 8 | all | +0.0040 | [+0.0003, +0.0081] |
| 8 | code | -0.0007 | [-0.0022, +0.0008] |
| 8 | GSM8K | +0.0025 | [+0.0003, +0.0047] |
| 8 | primer | +0.0122 | [-0.0018, +0.0275] |
| 4 | all | +0.0046 | [+0.0009, +0.0087] |
| 4 | code | -0.0008 | [-0.0022, +0.0006] |
| 4 | GSM8K | +0.0039 | [+0.0016, +0.0062] |
| 4 | primer | +0.0122 | [-0.0018, +0.0275] |

Logits relative L2 against alone, maximum: 0.88 (B = 8), 0.73 (B = 4). Batched answers at 8 streams against bench: 24 of
26 diverged (logprob bits included), 14 of them in their tokens, the first differing token at index 0 in the median;
mean |Δlogprob| over the matching prefix, per answer: median 0.015, maximum 0.059. The two ranks' `sequence ended` lines
were equal for all 333 sequences; cancel and preemption under load passed; lowest available memory 44.7 GB.

### Batched DSpark serving

One `leoctl acquire` session compares batched DSpark, batched plain and time-sliced DSpark on one build, against a
baseline build: `tools/batching-session.sh --only dspark`, with its report `tools/batching-report.py dspark`. The
prerequisites of "Batched serving" apply, plus the baseline's release binaries and commit and two MoE route sets on
both Macs (identical). On the lock host, in the worktree:

```sh
CARGO_BUILD_JOBS=6 cargo build --release --workspace && tools/check.sh
export TB=<the http_e2e test binary, as in "Batched serving">
export BASE_BIN_DIR=<baseline release binaries> BASE_BUILD_REV=<baseline commit>
export LEO_MOE_ROUTES=<directory with v2x5.bin and v6x5.bin>
bash tools/batching-session.sh --dry-run --only dspark "$PWD" <other host's ssh alias>   # prints every command
leoctl acquire --hosts all --timed exclusive --shm attach --timeout 3600 --duration 9000 -- \
  bash tools/batching-session.sh --only dspark "$PWD" <other host's ssh alias>
```

The session records both arms' binary hashes and commits (`bins.tsv`, `builds.txt`), checks the live quiet status before
each arm, sets the regime explicitly per phase, and runs:

| Phase | Build | `dspark_batch_from`, launch | What runs |
|---|---|---|---|
| A1, A2 | baseline, first and last | default | `bench d5 --identity --regression-prompts` (B = 1 reference bits), serve, `concurrent_speed` at 1 stream (code) |
| gates | candidate | – | `regression`; the same bench (bits must equal the baseline's) and workload references; the four paired NLL runs (`--nll-batch 8`, `4`, and `6` with verify rows `6,5,5,4,3,2` and `5`); the `batch`, `verify-batch`, `draft`, `stages` and `moe` probes |
| spec | candidate | 2 | `served_equals_bench` (exact), `sampled_request`, `concurrent_speed`, `concurrent_equals_bench` at 8 (`LEO_E2E_EXACT=0`), `staggered_join`, `cancel_under_load` |
| plain | candidate | 2, `--decode plain` | `concurrent_speed` |
| sliced | candidate | 9 | `concurrent_speed`; `concurrent_equals_bench` at 4, exact |
| repeat | candidate | 2 | `concurrent_speed` (the spread) |
| trace | candidate | 2, `LEO_TIMELINE=1` | `concurrent_speed` at 2 and 6 streams, code, 96-token cap (the cycle split) |
| shipped | candidate | default, cache on, `--drain-grace 3` | `concurrent_speed` on the `mix` set at 2, 4, 6; `staggered_join`; `preempt_under_load` |

Gates (`summary.md`, exit 1 on a failure): the exactness, rank, cancel and preemption checks above, the four NLL runs
within ±0.005 nats/token per set (the primer set of the batched decode runs within the d5 interval of docs/design.md
section 1: its three prompts form a 3-row batch at any B), an unchanged quiet setup, build evidence and the cycle split
present. Throughput, crossovers, τ, rows per cycle and the depth-1 share are reported, not gated.

- **Arrivals** (`LEO_E2E_ARRIVALS`): `closed` (each client sends its next request when its previous response completes)
  and `burst` (a barrier releases one request per client, and the next wave waits for every response).
- After every sync that installs a build, a capped 96-token code pass warms it up (a new binary's first pass is 2–2.5×
  slow); its records are not reported.
- Prefill batching stays off, so the equality gates and measurements stay comparable; use `--only prefill` below to
  compare it. `LEO_BATCHING_BATCHED_OVERLAY` may add an arm from a file of bare-key `[serve]` assignments.
- `python3 tools/batching-report.py dspark SESSION [REFERENCE-CLIENT]` reports per-request p50 and pooled decode tok/s,
  TTFT p50 and p90, the aggregate completion rate and, at 6 streams, the gap to the steady cycle rates below.
  `LEO_BATCHING_REFERENCE` (or the argument) adds an archived closed-loop client JSONL; an archived run is not a
  same-session A/B.

**Refreshing the depth policy's cost constants** (`adapt.rs` `VERIFY_MS0`, `VERIFY_MS_ROW`, `DRAFT_MS0`,
`DRAFT_MS_ROW`; docs/dspark.md section 5) after a kernel change that moves the batched verify or
draft cost:
1. Probe grid on the new build, in one acquire: `leo-rank probe verify-batch --streams 2,3,4,6,8 --rows 2,3,4,5,6
   --mix 6,5,5,4,3,2 --head greedy,sampled --ctx 2048 --collective tp` and `probe draft --streams 1,2,3,4,6,8
   --depths 1` and `--depths 5` (plus `--depths 5,5,1,5,1,5` and `1,2,3,4,5,3` at 6 streams) `--pick
   greedy,sampled --path prepared --mode batched --collective tp`.
2. Least-squares fit of `wall_p50_ms` from the probes' JSONL: the verify over the call's rows N (every case with N
   ≤ 32, greedy and sampled pooled: `VERIFY_MS0 + VERIFY_MS_ROW · N`), the draft over draft rows
   (`DRAFT_MS0 + DRAFT_MS_ROW · rows`; a per-stream term fits to zero). Record the residuals. Always read the run
   directories of this session by their exact names.
3. Write the four constants into `crates/leo-model/src/dspark/adapt.rs` (with the date, method and build in their doc
   comments) and the same values into `tools/dspark-trace.py`.
4. Update the pin both carry, `call_ms([6, 2, 4], 11)` (`adapt::tests::call_costs` and `dspark-trace.py
   --self-test`), and the figures quoted in `adapt::tests::coupled_by_the_call` if they moved; run `cargo test -p
   leo-model adapt` and `python3 tools/dspark-trace.py --self-test`. The solo tables and `greedy_frozen_hash` do not
   change.
5. Replay: `python3 tools/dspark-trace.py --replay <traced serve run>/rank0/log` (a `--only dspark` session's
   `serve-trace` and `serve-spec` runs; `--verify-ms` and `--draft-ms` try candidate constants before editing) and
   compare the rule against `no_others`, `fixed_k` and `fixed_1`. It leaves out the cycles of sampled requests that this
   policy does not rule (docs/dspark.md section 5, "Drafting by survival"), and prints how many. From a build that has
   that rule, take greedy traces.

The current grid and fit (2026-12-09) are in "The join against the row cap alone, and the refit" below.

**Results (2026-12-05).** Two full `--only dspark` sessions, `max_sequences = 8`, d5, prefix cache off; the second one's
numbers (its candidate had no faster ragged attention, two-link sums or faster batched draft yet). Closed-loop
`http_e2e` clients, streamed with logprobs; per-stream tok/s is the median over a wave's requests from first token to
end (the other streams' prefill slices count), aggregate the wave's tokens over its wall time; 6 requests per cell at
1-3 streams, 2 × B above. Per stream / aggregate tok/s; TTFT is batched DSpark's:

| Set | Streams | TTFT p50 / max ms | Batched DSpark | Batched plain | Time-sliced |
|---|---:|---:|---:|---:|---:|
| code | 1 | 266 / 289 | 155.5 / 103.9 | – | – |
| code | 2 | 321 / 552 | 90.9 / 117.9 | 64.6 / 84.1 | 73.4 / 103.7 |
| code | 3 | 554 / 811 | 67.2 / 125.8 | 43.0 / 87.3 | 48.3 / 105.7 |
| code | 4 | 703 / 1061 | 59.7 / 134.7 | 37.8 / 100.5 | 37.8 / 109.3 |
| code | 6 | 1050 / 1575 | 39.8 / 142.2 | 29.1 / 117.9 | 23.3 / 107.9 |
| code | 8 | 1399 / 2104 | 25.7 / 135.9 | 23.7 / 125.8 | – |
| GSM8K | 1 | 336 / 356 | 138.9 / 96.3 | – | – |
| GSM8K | 2 | 376 / 623 | 79.3 / 115.2 | 55.6 / 89.7 | 63.9 / 97.1 |
| GSM8K | 3 | 638 / 940 | 61.5 / 129.9 | 41.3 / 96.9 | 43.8 / 99.7 |
| GSM8K | 4 | 804 / 1246 | 48.1 / 139.4 | 36.6 / 110.2 | 30.6 / 101.0 |
| GSM8K | 6 | 1252 / 1869 | 36.9 / 147.0 | 29.3 / 132.4 | 21.6 / 98.4 |
| GSM8K | 8 | 1530 / 2495 | 28.8 / 148.8 | 26.4 / 148.1 | – |
| thinking | 1 | 353 / 378 | 118.5 / 95.8 | – | – |
| thinking | 2 | 401 / 681 | 74.2 / 119.5 | 57.6 / 98.4 | 59.3 / 99.6 |
| thinking | 3 | 711 / 1040 | 54.6 / 130.7 | 42.3 / 108.7 | 40.8 / 100.3 |
| thinking | 4 | 883 / 1364 | 49.9 / 143.9 | 38.5 / 123.8 | 30.9 / 102.6 |
| thinking | 6 | 1349 / 2034 | 35.8 / 156.0 | 29.7 / 144.0 | 20.8 / 101.7 |
| thinking | 8 | 1674 / 2712 | 26.4 / 167.1 | 27.5 / 165.3 | – |

- **`dspark_batch_from` = 2:** batched DSpark is ahead of time slicing from 2 streams on and of batched plain at every
  count to 8 on the geometric mean (docs/design.md section 4, "Batched DSpark", has the ratios). With the join and the
  row cap (2026-12-06) the ratios are 1.31 / 1.69 / 1.82 / 1.95 over time slicing and 1.45 / 1.45 / 1.35 / 1.22 over
  batched plain at 2 / 4 / 6 / 8 streams. Treat 5 % as the cell noise.
- **Steady-state cycle rates at 6 streams** (traced cycles, 2026-12-05; `tools/batching-report.py` `STEADY_B6`): 59.5
  tok/s per stream on code; 49.9 on GSM8K and 43.3 on thinking are lower bounds (from the served phase's cycles,
  join-time prefill slices included).
- **The cycle's split** (code, 6 streams, 145 traced cycles): 86.9 ms per cycle at 27.3 rows and τ 5.17: about 63.5 ms
  verify, 11.5 draft and 11.9 of host and engine overhead (`begin` 3.4, `settle` 0.6). 2 streams: 44.5 ms at 10.1 rows,
  τ 5.01, 112.7 tok/s per stream. On 2026-12-06 the GPU was busy 98-99 % of every batched tick, so that overhead is GPU
  work, not host time.
- **Served against steady** (2026-12-06, traced): at 6 code streams 60.1 tok/s inside a stream's own cycles against 41.1
  served (pooled): the others' prefill takes 27.0 % of the span. A served prefill tick took 199-363 ms for prompts of
  72-532 tokens; batched prefill (below) shares it.
- **The goal of 80 × 6 = 480 tok/s is not met.**
- **Exactness.** B = 1 bench bits equal the baseline's; served == bench (18 requests) and the time-sliced regime at 4
  streams (26 requests) exact; `sequence ended` lines equal on both ranks in all 8 serving phases. Concurrent batched
  answers first differ from bench's at logprob position 2-87, mean |Δlogprob| over the common prefix 0.001-0.053. Paired
  ΔNLL (27 texts, 3,051 tokens) of `--nll-batch 6 --nll-verify-rows 6,5,5,4,3,2`: +0.00115 [+0.00009, +0.00223]; of `5`:
  +0.00040 [−0.00073, +0.00155].
- **Cancel, join, preemption.** Under 8 streams a disconnect during a prefill dropped in 1.0 s and one during decode in
  1.9 s; staggered requests joined batched cycles on both ranks; on a preemption with a 3 s grace the long requests
  ended with the shutdown error 3.1 s after the signal. Available memory stayed at 40.3 GB or more.

### The join against the row cap alone, and the refit (2026-12-09)

Two Macs, resident segment, no throttle, `max_sequences` 8, `dspark_batch_from` 2, d5, prefix cache off,
`concurrent_speed` closed loop (2 · B requests per cell) and, for code, burst arrivals. "Join" is the shipped engine: a
new request joins the batched group at once, under the 32-row cap; "cap-only" (a local build, not kept) gives it a tick
of its own first. Means over the undisturbed passes, three with the join and four without (three more passes were
excluded: the first after a sync, and the first two of the second session, are cold starts):

| set | B | arrivals | join: tok/s p50 | cap-only: tok/s p50 | join: aggregate | cap-only: aggregate | join: TTFT p50 / p90 ms | cap-only: TTFT p50 / p90 ms |
|---|---:|---|---:|---:|---:|---:|---|---|
| code | 2 | burst | 110.6 | 114.2 | 136 | 135 | 340 / 405 | 356 / 422 |
| code | 2 | closed | 98.1 | 96.7 | 136 | 137 | 268 / 350 | 287 / 363 |
| code | 4 | burst | 89.5 | 74.4 | 174 | 159 | 679 / 720 | 712 / 772 |
| code | 4 | closed | 66.2 | 66.8 | 177 | 164 | 492 / 632 | 574 / 686 |
| code | 6 | burst | 56.6 | 59.8 | 163 | 163 | 975 / 1027 | 1027 / 1114 |
| code | 6 | closed | 47.4 | 46.4 | 182 | 175 | 794 / 1017 | 808 / 1103 |
| code | 8 | burst | 45.6 | 45.8 | 176 | 172 | 1278 / 1332 | 1351 / 1457 |
| code | 8 | closed | 34.0 | 33.0 | 183 | 176 | 966 / 1320 | 1021 / 1445 |
| gsm8k | 2 | closed | 84.4 | 81.9 | 121 | 118 | 375 / 668 | 400 / 690 |
| gsm8k | 4 | closed | 53.6 | 52.8 | 149 | 148 | 797 / 1172 | 800 / 1225 |
| gsm8k | 6 | closed | 41.9 | 40.5 | 161 | 155 | 1232 / 1746 | 1206 / 1839 |
| gsm8k | 8 | closed | 34.8 | 35.5 | 174 | 167 | 1681 / 2329 | 1610 / 2454 |
| thinking | 2 | closed | 82.8 | 79.3 | 138 | 130 | 400 / 653 | 421 / 684 |
| thinking | 4 | closed | 53.8 | 54.1 | 162 | 152 | 887 / 1318 | 890 / 1372 |
| thinking | 6 | closed | 38.4 | 39.5 | 176 | 169 | 1198 / 1934 | 1357 / 2027 |
| thinking | 8 | closed | 32.0 | 29.5 | 188 | 178 | 1658 / 2567 | 1659 / 2690 |

- Aggregate is equal or higher with the join in 15 of 16 cells (code 2 closed: 136 against 137); TTFT p50 is lower in 14
  of 16 (higher at GSM8K 6 and 8, by 2-4 %). Per stream the join is ahead by 3-20 % at code 4 burst, thinking 8,
  thinking 2, GSM8K 2 and 6, behind by 3-6 % at code 2 burst, code 6 burst and thinking 6, and within ±3 % elsewhere.
- The row cap (2026-12-06, one or two passes per arm): per stream at 8 streams code +6-15 %, GSM8K +6-14 %.
- A serve can refuse its first request (413), or since 2026-12-25 let it wait, right after the previous serve's
  teardown, while the lock host's idle sample is still low (44 GB available then, 49-50 GB settled): wait for 48 GB
  available on both Macs before each serve.
- **Host-side GPU idle per batched cycle** (traced, code): rank 0 0.78 ms of 43.6 (1.8 %) at 2 streams and 1.57 of 86.2
  (1.8 %) at 6; rank 1 0.99 ms (2.3 %) and 3.23 (3.8 %).

**Cost grid** (`probe verify-batch`, TP, ctx 2048, 20 reps, wall p50 ms of the verify, the host read and the rollbacks,
greedy; sampled is 0.1-1.1 ms more):

| Streams \ rows per stream | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| 1 | 15.7 | 23.7 | 25.0 | 25.2 | 27.5 |
| 2 | 24.0 | 26.9 | 29.3 | 32.2 | 33.1 |
| 3 | 26.6 | 32.0 | 36.0 | 40.0 | 45.2 |
| 4 | 29.0 | 33.8 | 37.5 | 45.5 | 49.8 |
| 6 | 34.6 | 43.6 | 50.2 | 60.7 | – (N > 32) |
| 8 | 38.3 | 50.0 | 62.0 | – | – |

Ragged 6, 5, 5, 4, 3, 2 55.8, 6, 6, 5, 5, 5, 5 62.4 and 2, 6, 2, 6 38.5. **Fits** (least squares, greedy and sampled
pooled), the depth policy's constants (docs/dspark.md section 5): verify 18.134 + 1.3913 · N (the 50 cases of two or
more streams with N ≤ 32, RMS 1.35 ms; all 60: 17.72 + 1.412 · N); draft (`probe draft`, ctx 512, prepared, batched;
depths 1 and 5 for 1-8 streams and 5, 5, 1, 5, 1, 5 and 1, 2, 3, 4, 5, 3 for 6) 2.641 + 0.1767 · rows (28 cases, RMS
0.39 ms; a per-stream term fits to −0.04 ms, RMS 0.38: dropped).

**The second verify block** (`probe verify-batch --chained`: consecutive blocks of at most 32 rows and 8 streams, one
`verify_batch` each, one host read of all, then the rollbacks; wall p50 ms, greedy):

| call | rows | blocks | ms | the depth policy's `verify_ms` (N) |
|---|---:|---:|---:|---:|
| 5 × 6 | 30 | 1 | 62.6 | 59.9 |
| 5 × 6 + 3 | 33 | 2 | 85.8 | 64.6 |
| 5 × 6 + 6 | 36 | 2 | 89.4 | 70.5 |
| 7 × 5 (6 × 5 + 5) | 35 | 2 | 85.7 | 68.5 |
| 8 × 5 (6 × 5 + 2 × 5) | 40 | 2 | 93.1 | 78.3 |
| 8 × 6 (5 × 6 + 3 × 6) | 48 | 2 | 106.9 | 94.0 |
| 8 × 4 | 32 | 1 | 61.8 | 62.7 |
| 8 × 2 | 16 | 1 | 38.8 | 40.4 |
| 9 × 2 (8 + 1 streams) | 18 | 2 | 54.9 | 43.2 |
| 12 × 2 (8 + 4) | 24 | 2 | 67.1 | 51.5 |
| 16 × 2 (8 + 8) | 32 | 2 | 76.2 | 62.7 |
| 16 × 3 (8 + 8) | 48 | 2 | 99.5 | 94.0 |

A second block costs what a block of its own rows costs alone (5 × 6 + 3 adds 23.2 ms, a 3-row block alone 23.7). The
depth policy prices such calls 5-21 ms low, which only matters for calls of more than 8 streams: up to 8 are capped at
32 rows.

**The refit's effect.** With every stream at depth 5 the break-even tokens per cycle (first-token acceptance 0.85) moved
from 2.81 / 3.14 / 3.39 / 3.61 / 4.19 / 3.63 / 2.96 to 2.72 / 3.02 / 3.27 / 3.48 / 4.01 / 3.51 / 2.89 at 2-8 streams (B
= 1 is the solo table, unchanged). Served (code and GSM8K at 2, 4 and 8 streams, three passes per arm) no change was
resolved: per stream p50 differs by at most 0.3 tok/s except GSM8K at 8 streams, which alternates between two levels.

### Batched prefill serving

Use `tools/batching-session.sh --only prefill` with the pre-feature main build as baseline and the candidate built
on the lock host. Keep main's deployed binaries first on the caller's PATH so cleanup restores them and the
configuration before release. Build the candidate's release `http_e2e` test before acquiring. The segment must
already be resident and the whole window must fit outside quiet hours. Estimate: 185 min without the optional arm,
205 min with it; reserve 4 h including margin and restore.

```sh
bash tools/batching-session.sh --dry-run --only prefill "$PWD" "$RANK0_SSH"
TB="$HTTP_E2E" BIN_DIR="$CANDIDATE_RELEASE" BASE_BIN_DIR="$BASE_RELEASE" BASE_BUILD_REV="$BASE_REV" \
  leoctl acquire --hosts all --timed exclusive --shm attach --timeout 3600 --duration 14400 -- \
    bash tools/batching-session.sh --only prefill "$PWD" "$RANK0_SSH"
```

All arms use the resident segment, with prefix cache disabled, 8 admission slots and d5.
The baseline runs both arrival sweeps after warm-up. The candidate warms up and
runs `regression`, single-request identity references, and six real-weights prefill NLL comparisons. Short parts are
text-dependent token windows, deduplicated before grouping; the report pools distinct texts per MoE transition.
The candidate then alternates off, on, off, on. Each pass warms up and runs closed-loop and burst code, GSM8K
and thinking at 2, 4, 6 and 8 streams. The on arms use a 4096-row cap. The optional 1024-row arm runs last, only
if at least 30 minutes remain in the active budget. The first on arm also checks one request at a time against
bench and records a separate short 6-stream code burst with timeline capture. The timing probe compares each
joint pass with the sum of its solo prefills.

`python3 tools/batching-report.py prefill SESSION` prints per-pass p50 tok/s per stream, aggregate tok/s, TTFT
p50/p90 and (at 6 streams) the steady-minus-served gap. It reports paired on-minus-off changes and the two
passes' spread. The gates cover same-path controls, paired ΔNLL for short parts that change path, both ranks'
sequence digests, the B=1 comparisons, quiet setup and the 24 GB memory floor; each serve waits for at least
48 GB available on both hosts before launch.

**Results (2026-12-10, two Macs, unthrottled).** `served_equals_bench` passed with batched prefill enabled, the B = 1
references matched the build before bit for bit, and all 1,646 served sequence digests matched across ranks. Minimum
available memory was 36.47 GB on host-a and 37.60 GB on host-b.

**Exactness on real weights.** The six `bench --nll-prefill-batch` runs paired solo and batched prefills with taps on,
scoring the greedy continuations from both caches under both paths (up to 128 tokens each). Code (HumanEval and MBPP)
used cuts of 8/24, 8/16, 31/31 and a four-part uncut control; GSM8K 8/24 and 8/16. All same-path controls were
byte-equal, including the taps. Changed parts were pooled by MoE transition, deduplicating the part token sequences
across runs. The gate requires at least 100 distinct parts and a 95% paired text-bootstrap interval (10,000 resamples)
wholly within ±0.005 nats/token. The symmetric estimate averages the two generation directions after token weighting
each direction separately.

| MoE transition | Distinct parts | Paired ΔNLL (nats/token), 95% CI |
|---|---:|---|
| grouped → NAX | 122 | −0.00118 [−0.00387, +0.00164] |
| grouped → unsorted | 122 | 0 [0, 0] |
| unsorted → NAX | 222 | +0.00048 [−0.00091, +0.00187] |

Peak first-step logits relative L2 was 0.67 on 8-row parts; peak taps relative L2 was 0.54. Per-set intervals with 20–50
texts were wider and are not the gate: for example, code grouped → NAX −0.00175 [−0.00626, +0.00295] and HumanEval
unsorted → NAX +0.00287 [−0.00120, +0.00682] in the 8/24 mix.

**Prefill probe** (`probe prefill --parts batch`, real code prompts with taps on, 20 reps, wall p50): the solo sum
against one batched pass is 205 / 145 ms for 2 parts of 72 rows, 412 / 223 for 4, 616 / 310 for 6 and 822 / 380 for 8:
about 60–63 ms saved per additional part.

**Serving: batching on minus off.** Two warm passes per setting, 6–16 measured requests per cell. Per-stream tok/s is
the median first-to-last-token rate; aggregate includes TTFT and burst tails; TTFT starts at client send. At B ≥ 4
(code, GSM8K, thinking; closed loop and burst), TTFT p50 fell by about 90–870 ms and p90 by about 175–890 ms, with the
reduction larger than either setting's repeat spread in every cell, and aggregate rose in every one of those cells (+5.5
to +39.2 tok/s). Per-stream gains were mainly in closed loop at B = 6–8; burst per-stream rates were mostly unchanged.
At B = 2 there was no useful gain (burst TTFT p50 19–24 ms higher on GSM8K and thinking): the first arrival typically
prefills alone before the second is admitted. No arrival hold is used.

B = 6 levels (off → on; each side averages its two passes):

| Set | Arrivals | p50 tok/s/stream | Aggregate tok/s | TTFT p50 (ms) | TTFT p90 (ms) |
|---|---|---:|---:|---:|---:|
| code | closed | 47.3 → 49.6 | 176.2 → 205.1 | 783.3 → 562.3 | 1014.0 → 641.0 |
| code | burst | 56.8 → 57.7 | 164.7 → 190.3 | 975.6 → 612.6 | 1028.3 → 656.4 |
| gsm8k | closed | 40.0 → 43.3 | 155.2 → 174.1 | 1225.1 → 903.9 | 1746.1 → 1229.4 |
| gsm8k | burst | 57.4 → 57.5 | 162.8 → 186.7 | 1808.6 → 1260.4 | 1811.9 → 1262.5 |
| thinking | closed | 37.5 → 38.7 | 171.9 → 183.2 | 1227.9 → 898.6 | 1936.6 → 1341.0 |
| thinking | burst | 49.9 → 49.9 | 175.3 → 192.3 | 1937.9 → 1346.8 | 1955.6 → 1356.6 |

Keep `prefill_batch_from = 2`, the smallest useful group when tails are already available, and `prefill_batch_rows =
4096`: a 1024-row cap did not consistently narrow the B = 6 gap to the steady rate (4096 / 1024 rows, closed loop: code
+9.9 / +9.1, GSM8K +6.7 / +6.8, thinking +4.6 / +4.6 tok/s per stream) and was slower to first token on GSM8K and
thinking.

## 9. After a reboot: the IOGPU wired collector

Two settings are lost at a reboot. The [README](../README.md#1-prepare-both-macs) has a LaunchDaemon that sets both at every
start. The first is the GPU's memory limit, on both Macs:

```
sudo sysctl iogpu.wired_limit_mb=237568
```

The test machines have had it at every start since 2026-11-24. Leo does not check it. The second is the collector:

macOS's IOGPU wired-memory collector must be off on both Macs. The setting is not persistent: set it again after
every reboot.

```
sudo sysctl iogpu.disable_wired_collector=1            # on host-b
ssh -t <host-a alias> sudo sysctl iogpu.disable_wired_collector=1
```

Check (both should print `1`):

```
sysctl -n iogpu.disable_wired_collector
ssh <host-a alias> sysctl -n iogpu.disable_wired_collector
```

### The launcher's warning

`leoctl run` and `leoctl serve` read `iogpu.disable_wired_collector` on every host before they start the ranks. For
each host where it is not `1` (an unreadable value counts as on, the macOS default) they log a warning, e.g.:

```
2026-12-02T12:00:00.000000Z  WARN leoctl::launch: [launch] iogpu.disable_wired_collector is "0" on host-a (want 1): ...
```

and go on. With the collector on, it unwires the weight buffers during long prefills: expect a ~1 s first-decode
stall after prefills of 8K tokens or more, and 16K TTFT above the gate. Timed runs made with the warning are not
comparable; set the sysctl and run again.

Each rank's `iogpu_disable_wired_collector` (the value read, or null when unreadable) is recorded in
`<state>/launch.json` and the run's `status.json`, and each rank writes it in its `init.json` too. Why the
collector matters: docs/design.md section 6, "GPU residency set".

## 10. Observability

The three tools send human-facing logs to stderr through `tracing` (rank logs are in the run directory).
All use tracing-subscriber's default formatter with timestamps, levels and targets, and colour only on a terminal.
Rank logs redirected to files have no ANSI colours. `leoctl` reserves stdout for `--json` results (section 11) or
the command run by `acquire`; existing data lines are unchanged.
The default log filter is `info`; `RUST_LOG=warn` keeps warnings and errors, and
`RUST_LOG=info,leo_engine=debug` adds engine diagnostics. Set it in the process's environment (the launcher
does not forward it to ranks). The filter does not affect `--json` results or the trace sampling ratio.

### Traces in Jaeger

On the lock host, open http://127.0.0.1:16686 and choose the service:

- `leo-rank`: use `leo.rank` to tell the ranks apart. On rank 0, each `request` has `chat.encode` and an
  `engine` child. Inside `engine`, look for `prefix.plan`, `prefix.restore`, `prefill` (with one
  `prefill.chunk` per computed chunk), `decode` and `prefix.insert`. A request without generation has no
  engine child. Rank 1 has its own engine trace with the same request ID. Decode does not emit per-token spans.
- `leoctl`: look for launch (including ready), preemption, drain and stop, and the `fill` of a hold's part on host-b.

Scripts can use Jaeger's v3 API: `GET /api/v3/services` and `GET /api/v3/traces` on the same port. For a trace
search, pass `query.service_name=leo-rank` and `query.start_time_min` (UTC in RFC 3339). The `trace_id` in a
`leo.requests` row can also locate that request in Jaeger when its trace was sampled and exported.

### Configuration and rank 0 forwards

Set `[observability]` in the config (section 2) and install it with `leoctl sync`. Leo processes read `$LEO_CONFIG`
if set, else the config path; a launch sets `$LEO_CONFIG` to each host's synced config.

| Key | Meaning |
| --- | --- |
| `otlp_endpoint` | OTLP/HTTP traces URL; on the lock host use `http://127.0.0.1:14318/v1/traces`. Omit to disable trace export. |
| `trace_sampling` | Fraction of root traces kept, from 0 to 1 (default 1). |
| `clickhouse_url` | ClickHouse HTTP URL; on the lock host use `http://127.0.0.1:8123`. Omit to disable row export. |
| `clickhouse_database`, `clickhouse_user` | Defaults `leo`, `default`; the committed schema and dashboard use the `leo` database. |
| `resources_interval_s` | Per-rank sample period (default 10 s). Request boundaries also request samples. |
| `batch_size`, `flush_interval_ms`, `max_buffer` | Row batch size, flush interval and row-buffer bound (defaults 100, 2000 ms, 10000 rows). A full buffer drops the oldest rows and counts the drops. |

For the loopback URLs above, `leoctl run` and `leoctl serve` add
`ssh -R 127.0.0.1:14318:127.0.0.1:14318 -R 127.0.0.1:8123:127.0.0.1:8123` to the rank 0 connection. The
forwards carry traffic from host-a's loopback to the existing endpoints on host-b and last for the SSH connection.
The holder that `leoctl hold` starts on host-a gets no forward and exports no traces; its logs are in the hold's run
dir. If a port is already bound, the rank's SSH connection ignores the bind failure, which does not abort the launch.
If data is missing, check that the loopback port on host-a still reaches the intended endpoint. Export failures do not
fail a request or run.

### ClickHouse and Grafana

Set `LEO_CLICKHOUSE_PASSWORD` in the writer process's environment or put the password on the first line of
`~/.config/leo/clickhouse-password` with mode 0600. Install the file on **both Macs**: rank 0 is remote and the
launcher does not pass the password over SSH. Never put credentials in `leo.toml` or the repo.

On the lock host, from the repo, apply the schema (safe to rerun):

```sh
tools/clickhouse-apply.sh
```

The script defaults to the local forward and user `default`; for a different server pass
`tools/clickhouse-apply.sh <http-url> <user>`. It sends one statement from `ops/clickhouse/leo.sql` per POST.

In Grafana, choose **Dashboards → New → Import**, upload `ops/grafana/leo.json` and import it. On the dashboard,
select the provisioned **ClickHouse** datasource (`agent-clickhouse`) if it isn't already selected. Its default
database is `agent`; this dashboard explicitly queries `leo.*`. Choose a time range with Leo runs.

| Table | What to look for |
| --- | --- |
| `leo.requests` | One row per HTTP request: TTFT and decode rate, queue wait (`queue_ms`) and the wait for memory in it (`memory_wait_ms`), `concurrency` (the legacy admission snapshot: running and prefilling sequences when it joined, itself included; section 6), `streams_mean` / `streams_min` / `streams_max` and `competing_prefill_ms` (the live decoding streams over its rate clock and the prefill time beside it; NULL = unknown, see below), prompt tokens reused vs computed, full blocks hit by tier or missed, `reopened_tokens` (restored from SSD files of an earlier process; NULL from older builds), restore cost by tier, DSpark totals, and the result or disconnect. |
| `leo.prefill_chunks` | Throughput by start context for each standalone compute chunk, or time and bytes for a restored prefix block. Batched prefill parts have no row (section 6). |
| `leo.decode_blocks` | Decode throughput vs context at block start (128 generated tokens and the final partial block); DSpark cycles, depth counts and greedy vs sampled. |
| `leo.resources` | Memory and disk per rank: footprint, RSS, MLX, IOGPU, available memory, active KV and held weights; cache occupancy, free space and cumulative cache counters (including SSD writes, bytes and time); the SSD write backlog (dirty and spilled bytes, retrying blocks, spill drops), the open's SSD index (files, compatible, scan ms, files deleted as another build's, another domain's or damaged) and restart reuse (reopened files held and loaded); fans, GPU temperature, thermal pressure, GPU and whole-Mac power (section 12). |
| `leo.cache_events` | Cache inserts, rejected files and flushes (including on stop or preemption): a flush's `outcome` (`drained`, `deadline`, `failed`), blocks and bytes written, `left` (lost at exit), `skipped` and `dropped`. |
| `leo.launches` | Launch, ready, drain, preempt, stop and exit, with mode, elapsed time and `throttle` (section 12). |
| `leo.load_intervals` | Rank 0's engine load: one row per run of scheduler ticks with the same live decoding streams, prefilling sequences and throttle (cut at 1 s), with its wall time, ticks, batch rows, decode and prefill tick time, reported tokens (and the first-token ticks' share) and computed prefill rows. The source of live concurrency over time and aggregate tokens/s. |
| `leo.stream_segments` | Rank 0's per-stream decode speed: one row per segment of a stream's decode with a constant load (cut at 2 s or 128 tokens), with its live streams, competing prefill, context at its start, tokens, wall time, ticks and batch widths. |

`leo.requests.max_prompt_tokens` (`Nullable(UInt32)`) is the prompt-only memory limit at the exact admission
check, including requests refused with HTTP 413. It can be zero. It is null when no guard is active or admission
was not evaluated (for example, an earlier validation error or a drain before admission).

`leo.requests.memory_wait_ms` is how long the request waited for memory because it did not fit even alone (section 8,
"When memory is short"), 0 when it did not wait. `queue_ms` includes it for a request that ran. A request that was
refused after its wait has it with `http_status` 413 and a `queue_ms` of 0, and one whose client left while waiting has
it with `client_disconnect`.

Run `tools/clickhouse-apply.sh` before deploying writers that emit a new column. What an insert does with a column that
the table does not have depends on ClickHouse's `input_format_skip_unknown_fields`. At 1 (the lock host's server,
version 25.3.9.72, 2026-12-25) the row is stored without that value, and nothing says so. At 0 the insert is refused. The
writer then retries that batch and holds the rows behind it, of every table, until the column exists; beyond its buffer
the oldest are lost. Older writers keep working with the new column.

For ad hoc queries use `FINAL` (the tables deduplicate retries) and filter by `at` or `run`; join request details
on `request_id`. Leo writes no prompt or completion text to these tables. Cache blocks from other builds live in
another cache domain, so a build mismatch looks like `no_entry`. `iogpu_in_use` is NULL if macOS does not expose
the IOGPU in-use counter.

Compute-prefill `wall_ms` is first-half submit to final drain; pipelined chunks can overlap. `interval_ms` is the
time since the preceding chunk drained. Compute `tok_s` uses `rows / interval_ms` when available, else
`rows / wall_ms` (milliseconds converted to seconds); a zero denominator produces zero. Restore rows use their
own `wall_ms`. These are per-chunk estimates, not a replacement for end-to-end prefill throughput.

`resources.kv_live_bytes` is the logical cache and captured-block estimate of every running request together, on
each rank, published after each prefill slice and each request's end; it is not updated during decode. A
`request_end` sample takes the estimate the ending request still counts in. `launches.decode_mode` is empty for the
default mode; explicit modes are named.
Rows emitted by `leoctl` use rank 0.

### Per-stream decode speed and aggregate throughput

`requests` and `decode_blocks` rates mix loads: a request or a 128-token block often spans other requests joining
and leaving. `leo.load_intervals` and `leo.stream_segments` (rank 0 only, so tensor-parallel ranks are never
counted twice) cut time on the scheduler's own tick boundaries instead. The dashboard's "Concurrency and aggregate
throughput" row reads them.

Definitions (the module comments of `crates/leo-engine/src/load.rs` and `obs.rs` have the full rules):

- **Tick boundary:** the instant rank 0 takes right after scheduling a tick. Intervals tile the engine's busy wall time
  (admission, scheduling, the work, pacing rests); idle time is in no interval.
- **Load key** (`decoding`, `prefilling`, `throttle`): the sequences past their prefill at the boundary (those that have
  not reported a token yet included), the sequences in the prefill phase, and the engine-wide power target. `prefill_ms`
  is the wall time of the ticks that ran a prefill unit, measured, not inferred.
- **Batch width:** `decode_rows / decode_ticks` per interval, `width_sum / ticks` per segment. It differs from
  `decoding` when a group limit splits the set or DSpark sequences take turns.
- **First token:** the first token the engine reports for a request on rank 0, apart from the HTTP `ttft_ms`. A stream's
  rate clock starts at the end of that tick; the tick's tokens (`startup_tokens`) are in no segment.
- **`decode_tokens`:** tokens reported to clients, the first-token tick's included; `decode_tokens − startup_tokens` is
  the steady part. **`prefill_tokens`:** the prompt rows the prefill calls ran, the replay after a prefix hit included;
  restored tokens and the last prompt token are not.
- **Interval rows:** consecutive ticks with one key, cut at 1 s; `at` is the row's end.
- **Segments:** a stream's run of tick intervals with one key, closed when the key changes (`change`), past 2 s or 128
  tokens (`limit`), when the stream ends (`finish`) or is cancelled (`cancel`). `tok_s` = tokens / wall. A request's
  `streams_mean` is the stream-time-weighted mean of its segments' `decoding`, `streams_min` / `streams_max` their
  range, `competing_prefill_ms` their summed `prefill_ms`.

Windows: a row covers [`at` − `wall_ms`, `at`]. The panels spread each row over the windows it overlaps, in proportion
to the overlap, clipped to the selected range, and divide a window by its in-range wall time, idle included. Within one
tick the spread is an approximation; windows of 30 s or more keep it small. Never sum request rates for throughput: they
double-count overlapping requests and spike at completions. `crates/leo-obs` tests pin the queries; the ignored one runs
every dashboard query in `clickhouse local`: `LEO_CLICKHOUSE=<clickhouse program> cargo test -p leo-obs --lib
dashboard_queries -- --ignored` (never a live server; passed on 2026-12-12 with ClickHouse 25.3.9).

Reading the row: "Per-stream decode tok/s by live streams" is the experienced speed for each load; check "Sample
support" before trusting a cell (`LOW SUPPORT` below 30 stream-seconds), and compare `mean width` with `live streams` to
see whether the streams shared batches. "Busy time by live decoding streams" says which loads the engine spent its time
at. The request-level cross-check keeps only requests whose live streams stayed constant. "Concurrency telemetry
coverage" tells idle time from missing telemetry.

- Segments are quantized by whole ticks, so a short segment's rate is noisy: the rate tables weight percentiles by
  stream time and leave out segments under `min_ticks` (dashboard variable, default 8).
- `thinking` comes from the request's `requests` row (written when the request ends), so in-flight requests show
  `unknown`.
- NULL `streams_*` means unknown (rows from before this telemetry, a request that reported all its tokens in its
  first-token tick, or one cancelled before its rate clock started), never 1.

Rollout: apply the schema first (`tools/clickhouse-apply.sh`, additive, no change to existing rows), then copy the
binaries (`leoctl sync` inside your own `leoctl acquire`), then import `ops/grafana/leo.json`. A binary that writes
these rows before the schema has their tables gets its batches refused: the writer retries
and finally drops the oldest rows. Older binaries with the new schema are fine:
rollback is redeploying the older binary; leave the tables and columns.

Cost: 44 ns of rank-0 bookkeeping per tick with 8 decoding streams (2026-12-12, build host, rows off, mean of 10,000
synthetic ticks, dev profile) and about 10 `stream_segments` rows/s at 8 streams. Decode tok/s with the rows on vs off
was not measured on the two Macs.

## 11. Script output (`--json`)

Pass `--json` to `leoctl` to receive **one JSON object per result event, one line per object** (NDJSON) on
stdout. Every event has `schema` (integer, currently `1`) and `event` (string). Each line is flushed as the event
happens; `run`, `serve` and `hold` can emit more than one. Human logs still go to stderr. Keep the streams
separate; `RUST_LOG` filters logs, not events.

Fields whose values are unknown are `null`, not omitted. Ignore unknown fields: schema 1 may gain fields, but
removing or retyping a field requires a new version. A failure before a result exists (e.g. a preflight refusal
or invalid arguments) emits no object; check the command's exit status as well as its events. `acquire` and
`request-release` reject `--json` with exit 2. `acquire` passes through the acquired command's stdout, so write
`leoctl acquire … -- leoctl run --json …` (not `leoctl acquire --json …`).
`leoctl stop --service` reports success or failure by exit status, not a `stopped` event.

Scripts must not parse `leoctl`'s human output (stderr); use the v1 events below. The examples use jq.

Dated exception (2026-12-22): schema 1's `status` event drops `lock`, `run_lock`, `segment` and `epoch.coarse`.
No tool reads those fields. Removing a field that a tool reads still requires a new schema version.

### Schema 1

Text fields are strings unless otherwise noted. Paths are strings. An `int` is a JSON integer; a `number` may
include a fraction; durations reported as floats are JSON numbers.

| Command | Event | Fields in addition to `schema` and `event` |
| --- | --- | --- |
| `status` | `status` | `service` (service object or null); `max_prompt_tokens` (current ready serve's prompt-only memory limit as an int, or null if not reporting or unavailable); `prefix` (array of prefix-cache records); `prefix_unreachable` (array of host names); `quiet` (quiet object, below, or null when there is no config or the override is unreadable); `epoch` (epoch object, below); `leases` (array of lease objects, below; empty with no epoch); `leases_error` (string or null, below); `lease_queue` (array of `{seq, hosts, timed, live}`: the admission queue's tickets, `seq` an int, `hosts` an array of host names or null when unreadable, `live` a bool; empty with no epoch; null when the queue cannot be read); `lease_queue_error` (string or null); `timed_lock` (object, below). |
| `sync` | `synced` | `build_id` (leo's sha256), `synced` (UTC ISO timestamp), `by` (the host that synced), `hosts` (array of host names), `installs` (array, one per host: `host`, `data`, `state`, and `leo`, `leo-rank`, `leo-shmd`, `leoctl`, `config`: that host's absolute paths; the three aliases are `leo`'s siblings). |
| `hold` | `ready` | Emitted once both Macs advertise the generation: `hold_id`, `run_dir`, `model_dir` (basename), `generation`, `segment` (`state`: `resident`; `bytes` and `holder_pid`: ints; `expires`: Unix seconds, int; `manifest_sha256`: string), `ttl_s` (int), `expires` (Unix seconds, int), `ready_s` (float), `holders` (array of `{host, pid, bytes, fill_s, gbps, source}`; `pid` and `bytes` are ints, `fill_s` and `gbps` floats, and `source` is a string such as `hf`, `net` or `files`, or null if not reported). |
| `hold` | `released` | Emitted at the end if the hold was admitted, including on failure: `reason` (`ttl`, `release-request`, `signal N` or `failure`), `exit_code` (int), `run_dir`. |
| `run` or exclusive `serve` | `started` | `run_dir`, `label`, `kind` (`run` or `serve`), `throttle` (`serve --throttle`: `none`, the target GPU watts per Mac as a string, or `quiet`; `none` for `run`), `quiet_state` (with `quiet`: `{throttle, source, in_hours, until}` at launch; else null). |
| `run` or exclusive `serve` | `exited` | `run_dir`, `label`, `kind`, `exit_code` (int, launch status), `phase` (`exited`, `stopped` or `stop_unverified`), `elapsed_s` (float), `ranks` (array of `{rank, host, local, exit_code}`; `rank` is an int, `local` a bool, `exit_code` an int or null). Rank exit codes are what the launcher observed; the remote rank is observed through SSH. |
| Exclusive `serve` (under `acquire --hosts all --shm attach`) | `ready` | `url` (includes `/v1`), `mode` (`exclusive`), `decode`, `run_dir`, `label`, `throttle` (as in `started`). |
| Cooperative `serve` | `started` | `service_dir`, `label`, `mode` (`cooperative`), `scoped` (`true`). |
| Cooperative `serve` | `ready` | Emitted only on the first serving launch: `url` (front endpoint, includes `/v1`), `mode` (`cooperative`), `scoped` (`true`), `decode`, `preemptible` (bool), `label`, `run_dir` (that launch's path, or null if unavailable), `service_dir`, `lease` (the grant it serves under). Later state changes are in `status --json` and the service directory’s `events.jsonl`. |
| Cooperative `serve` | `exited` | `exit_code` (int), `state` (`stopped`, `failed` or `stop_unverified`), `launches` (int), `preemptions` (int), `service_dir`. |
| `stop` | `stopped` | `verified` (bool), `hosts` (array of host names), `left` (array of `{host, processes}`; `processes` is an array of `<pid> <command>` strings, and `left` is empty when verified). |
| `quiet on`, `off`, `auto` | `quiet` | `action` (`on`, `off` or `auto`) and the quiet object's fields after the change, at the top level. |
| `quiet status` | `quiet_status` | The quiet object's fields at the top level, `tz` (the zone `hours` are read in, or null), `hosts` (array of `{host, thermal, error}`: `thermal` is a thermal sample or null, `error` a string or null). |
| `thermal` | `thermal` | One per sample, a thermal sample's fields at the top level. |
| `lease verify` | `lease` | `host` (the host verified on), `grant`, `epoch`, `hosts` (array of host names), `timed` (`exclusive`, `shared` or `none`), `shm` (`none`, `attach`), `generation` (the attached segment generation or null), `check` (bool: `--check` was asked and a check may nest). |
| `status` (under a committed epoch) | `status` | `segments` (array, one per host: `host`, `generation`, `epoch`, `key`, `since` (all null with no advertisement), `live` (bool: the holder answers a probe; null when unknown), `error` (string or null: why the advertisement cannot be read, never shown as no segment)); `[]` with no epoch; null fields and an `error` for a host that cannot be read. |
| `segment` (under a committed epoch) | `segment` | `state` (`resident`, `other`, `none` or `unknown`), `generation` (when resident), `hosts` (array of each host's `advert`, `live`, `error`, `host`). |
| `epoch status` | `epoch` | `state` (as the status `epoch` object), `phase`, `id`, `detail`, `topology` (`{lock_host, anchors}`; null unless a managed epoch), `topology_error`, `witnesses` (array of `{host, state, error}` for the remote hosts; `state` is `present`, `absent` or `unreadable`), `witness_error`. |
| `epoch plan` | `epoch_plan` | `ready` (bool), `blockers` (array of strings). Exit 0 ready, 4 blocked. |
| `epoch begin` | `epoch_began` | `id`. |

`status.max_prompt_tokens` comes from a fresh loopback probe of the ready launch, not from the cooperative
front or a saved budget. An exclusive serve reports its own limit even while the cooperative service is
preempted. Human `leoctl status` prints `max_prompt_tokens=N` only when it knows the limit.

- **Service object:** `label`, `state`, `since` (UTC timestamp with milliseconds), `preemptible` (bool), `endpoint`, `supervisor_pid` (int),
  `launches` (int), `preemptions` (int), `run_dir` (path or null), `reason` (why it is down and waiting, section 6;
  string, or null while it serves or relaunches), `service_dir` (path), `lease` (`{grant, generation}`: the lease it
  holds and the segment generation it is attached to; both null while it holds none).
- **Epoch object:** `state` (`none`, `pending`, `committed`, `lost`, `orphan`, `corrupt`, `boot_changed`,
  `roots_mismatch`, `unreadable`, or `lease_host`: no journal says an epoch, but this host's lease directory, a remote
  host's witness of an epoch, stands or cannot be looked at), `phase` (`intent`, `planned`, `ending` or null), `id`
  (the epoch's id or null), `detail` (why the state refuses, or null). See docs/leases.md section 13.5.
- **Lease object:** `grant`, `epoch`, `hosts` (array of host names; null when neither its record nor its owner file
  reads), `timed`, `shm`, `pid` (int: the acquire that
  admitted it), `purpose`, `since`, `expires` (Unix seconds, ints), `duration_s` (int), `live` (bool: a holder keeps
  its record locked, `false` for an ended grant whose owner file is left until the next scoped acquire; null when the
  grants cannot be read, see `leases_error`). `pid`, `purpose`, `since`, `duration_s` and `expires` come from the
  advisory owner file, kept while the grant lives (also after its command exited, when a descendant holds it), and
  are null without one. `error` (string or null): what of this lease does not read (its grant record, its owner
  file); its `live` still comes from the record's lock, so a held record that does not read is live, not ended.
- A read that fails is never shown as absence: `leases_error` (string) says the list may be incomplete and `live` is
  null where it is unknown; `lease_queue` is null and `lease_queue_error` (string) says why. Both errors are null
  otherwise.
- **Timed lock:** `may_hold` (up to eight `{pid, what}` rows, pid an int, description a string; empty when
  free), `error` (null on success). When lookup fails `may_hold` is null and `error` says why.
- **Prefix-cache record:** `host`, `layout` (layout hash), `rank`, `memory`, `ssd`, `misses`, `pending`,
  `pending_bytes`, `spilled`, `retrying`, `spill_drops`, `writes`, `write_ms`, `write_skips`, `reopened_blocks`,
  `reopened_hits`, `startup`, `invalid`, `pid`, `updated` (Unix seconds). `memory` and `ssd` are objects with
  `bytes`, `budget`, `blocks` and `hits`; `startup` has `files`, `compatible` and `index_ms` (float, null while
  the header scan runs); `invalid` has `build`, `config`, `layout`, `format`, `position` and `damaged`. All
  numeric fields are ints except `write_ms` and `index_ms`. Stats files from older builds read with zeros for the
  fields they lack.
- **`decode`:** `plain` or `d<K>`, from the rank's `--decode` argument after `--`; defaults to `d5`.
- **Quiet object:** `hours` (`HH:MM-HH:MM` or null), `watts` (int GPU watts per Mac, or null): leo.toml's
  `[quiet]`; `override` (null, or `{mode, watts, until, set_at, live}`: `mode` `on` or `off`, `watts` int or null,
  `until` Unix seconds or null, `set_at` Unix seconds, `live` bool); `throttle` (`none` or the target watts as a
  string), `source` (`schedule`, `override` or `none`), `in_hours` (bool or null without hours), `until` (Unix
  seconds the state lasts until at most, or null).
- **Thermal sample:** `t` (Unix seconds, number), `host`, `fans_rpm` (array of numbers), `fan_rpm`, `temp_c` (GPU
  die maximum), `temp_gpu_mean_c`, `temp_cpu_c`, `gpu_w`, `package_w`, `power_window_s` (numbers or null),
  `pressure` (`nominal`, `moderate`, `heavy`, `trapping`, `sleeping` or null). Power is the mean over the
  `power_window_s` before `t`.

### Client example

On the lock host, with weights resident, no existing service and the latest build synced, run this in Bash under
`leoctl acquire --hosts all --shm attach` to start an exclusive server, wait up to 120 s for its own `ready` event,
and query it:

```bash
set -euo pipefail
L=$(command -v leoctl)
"$L" serve --json --label ready-example > serve.jsonl 2> serve.out &
pid=$!
trap '"$L" stop >> stop.out 2>&1' EXIT
# ev FILE EVENT: print the last matching v1 event; a partial line during a live write is ignored.
ev() { [ -r "$1" ] || return 0; jq -Rc --arg e "$2" 'fromjson? | select(type == "object" and .schema == 1 and .event == $e)' "$1" | tail -1; }
deadline=$((SECONDS + 120))
ready=
while (( SECONDS < deadline )); do
  ready=$(ev serve.jsonl ready)
  [ -n "$ready" ] && break
  kill -0 "$pid" 2>/dev/null || break
  sleep 0.1
done
URL=$(jq -er '.url | strings | select(length > 0)' <<< "$ready") || { echo 'server not ready; see serve.out' >&2; exit 1; }
curl -fsS --max-time 10 "$URL/models"
```

## 12. Quiet hours and power control

Leo can cap its GPU power so the Macs' fans stay quiet. Each Mac's GPU power is measured, and both ranks rest
between units of GPU work until the higher of the two readings is at or below a **target in GPU watts per Mac**.
Outputs do not change: a throttled request produces the same tokens and logprob bits as an unthrottled one. Only
its timing changes.

Nothing throttles by default. Without a `[quiet]` section and without `leoctl quiet on`, every launch runs
unthrottled.

### Configuration: `[quiet]`

leo.toml has an optional `[quiet]` section with two optional keys. **Neither key has a default**, and the repo's
leo.example.toml carries only a commented template:

```toml
[quiet]
hours = "HH:MM-HH:MM"   # your quiet hours
watts = N               # your target, GPU watts per Mac
```

- `hours`: the quiet window, start inclusive and end exclusive. It may wrap midnight; start and end must differ.
  It is read in **the lock host's system local time**. The launcher passes that zone to both ranks as `TZ` (from
  `$TZ`, else the zone `/etc/localtime` links to; with neither, the rank uses its own system zone). Nothing in
  Leo assumes a zone. Daylight-saving changes move the boundaries with local time.
- `watts`: the target in GPU watts per Mac, an integer from 1 to 2000.
- The schedule throttles only when **both** keys are set: inside `hours` the target is `watts`, outside it is
  unthrottled. With only one of them, nothing throttles unless an override says so.
- Unknown keys in `[quiet]` and malformed values are refused, with the key named in the error.

Pick the target from the measured curve below, not from these examples.

### `leoctl quiet`: overrides

Overrides are stored in `<state>/quiet.json` on **rank 0's host** (host-a). `leoctl quiet` writes the file
there over ssh (or locally when rank 0 is this Mac), atomically (temporary file, then `mv`). File format:
`{"mode":"on"|"off","watts":N|null,"until":<unix s>|null,"set_at":<unix s>}`. A live override wins over the
schedule.

- `leoctl quiet on [--watts N]` throttles now.
  - The target is `--watts N` if given, else `[quiet] watts`.
  - With neither, it refuses (exit 1) and names both `--watts N` and `[quiet] watts = N`.
  - A target outside 1..=2000 is a usage error (exit 2).
- `leoctl quiet off`: unthrottled now.
- Both `on` and `off` last until the next boundary of `[quiet] hours` (the next start or end, computed in the lock host's
  local time). Without `hours` they last until changed. An override whose `until` has passed is ignored.
- `leoctl quiet auto` removes the override, so the schedule decides again. It refuses (exit 1) unless both
  `[quiet] hours` and `[quiet] watts` are set, and names whichever is missing.
- `leoctl quiet status` shows:
  - the config, the override with its `until`, the effective throttle and what decided it
    (`schedule`, `override` or `none`);
  - for each Mac: GPU and package power, fan speeds, GPU and CPU temperature, and thermal pressure. The other
    host's readings come from `ssh <its alias> <its recorded leoctl> --json thermal --count 1`. Power needs a ~1 s window,
    so the command takes a few seconds.
- `leoctl status` adds one line:
  `--- quiet: hours …; watts …; override …; throttle … (source, until …)`.
- With `--json`: `quiet on`/`off`/`auto` emit a `quiet` event, `quiet status` emits `quiet_status`, and
  `leoctl status --json` gets a `quiet` field (section 11).

### `leoctl thermal`

`leoctl thermal [--every S] [--count N]` samples the Mac it runs on:

- one line per sample: GPU W, package W, each fan's RPM, GPU and CPU °C, thermal pressure;
- with `--json`, one `thermal` event per sample (section 11);
- each sample's power is the mean over the interval since the previous sample (the first sample's over 1 s);
- `--every` defaults to 1 s and must be at least 0.1 s;
- without `--count` it runs until interrupted;
- it needs no root and no `powermetrics`.

### Which launches throttle: `serve --throttle`

`leoctl serve --throttle none|<watts>|quiet` passes the same flag to `leo-rank`:

- `none`: unthrottled.
- `<watts>`: a fixed target.
- `quiet`: rank 0 evaluates `[quiet]` and the override at each admission.

Defaults:

- The **cooperative** `leoctl serve` (the supervisor) uses `quiet`.
- An **exclusive** `leoctl serve` under `leoctl acquire` runs unthrottled unless the session asks for
  `--throttle N` or `--throttle quiet`.
- `leoctl run` (bench, regression, ...) always runs unthrottled and passes no flag.

The flag belongs to leoctl: `--throttle` among the leo-rank args after `--` is refused.

The target is **engine-wide**, one for all running requests:

- rank 0 asks for it each time a request joins the set of running requests and holds it until the next admission;
- it travels to rank 1 in every tick (`Tick.throttle`), and each tick under a target carries its gap;
- a change (`leoctl quiet`, an hours boundary) takes effect **at the next admission**, for every running request;
- a request's rows carry the target it started under.

launch.json and the run dir's `status.json` record:

- `throttle`: the requested mode;
- for `quiet`, `quiet_state`: the quiet state at launch (`throttle`, `source`, `in_hours`, `until`).

### The controller

- **Measurement.** Each rank keeps a cumulative GPU energy counter (IOReport "Energy Model" `GPU Energy`, over completed
  1 s windows); rank 1 sends its counter to rank 0 every window, and rank 0 ignores a report older than 3 s. Rank 0
  takes each Mac's mean watts since its previous update and controls on **max(rank 0's watts, rank 1's watts)**, so
  neither Mac goes over the target.
- **PI controller on rank 0** (`leo-engine/src/pacer.rs`) on the relative error `(measured − target) / target`, updated
  at pacing points (engine ticks, and the end of each prefill chunk) at least 1 s apart, so a measurement spans whole
  busy + rest cycles. Its output is a **sleep ratio** `r`: a rest is `busy · r`, `busy` the wall time worked since the
  previous rest ended. Gains `KP = 0.5` and `KI = 1.0` per second, one update integrating at most 2 s; `r` is clamped to
  `[0, R_MAX]`, `R_MAX = 4`, so the GPU stays at least 20 % busy, with anti-windup at the clamp. Below target `r` falls
  to 0: idle or light load is not throttled. Without power measured since its previous update it holds the last ratio;
  its state carries over across admissions and idle spells.
- In simulation (idle 8 W, busy 180 W) the mean holds within 6 % of targets of 150, 90 and 50 W for busy intervals of 20
  ms to 4 s. These are simulation values; the measured curve is below.

### The gaps: how both ranks rest

The rests sit only at boundaries both ranks share, so the ranks never wait on each other in a collective, and neither
rests with a collective in flight.

- **Ticks.** Under a target every engine tick is a pacing point, before its work: rank 0 sends each gap in the tick's
  `gap_us`, and both ranks drain their GPU queue and rest exactly that, at most **1 s** per tick. A gap of 0 takes no
  drain, so light load keeps the decode's lookahead.
- **Prefill.** A throttled prefill runs with **one chunk in flight** instead of the pipeline's two. After each chunk
  every rank drains its GPU queue, and the ranks agree on rank 0's gap through one tiny all_gather, at most **15 s** per
  chunk. An unthrottled prefill keeps the pipelined path.
- **Drain.** A drain (SIGUSR1: a preemption by `leoctl acquire`, or a launcher drain) **unpaces**: no gap and no target
  from then on, and a running prefill stops resting from its next chunk. A throttled engine at night therefore does not
  stretch a preemption.
- **Exactness.** The rests change only timing: throttled outputs are bit-identical to unthrottled ones, and rank 0 and
  rank 1 stay bit-identical. `tools/power-sweep.sh`'s exactness probe checks it on the hardware (tokens and f32 logprob
  bits, a low target against `none`).

### Metrics

- **`throttle`**, one field, `none` or the target in GPU watts as a plain integer string (e.g. `"120"`). There
  is no separate quiet column.
  - `leo.requests`, `leo.prefill_chunks`, `leo.decode_blocks`: the target the request started under.
  - `leo.launches`: the effective target at launch.
  - Spans: the `engine`, `prefill.chunk` and leoctl's `launch` spans carry the same attribute.
- **`leo.resources`**, per rank, every sample:

| Column | What | Source |
| --- | --- | --- |
| `fan_rpm` | The fastest fan (RPM) | SMC `F<i>Ac` |
| `fan_rpm_min` | The slowest fan (RPM) | SMC `F<i>Ac` |
| `temp_c` | GPU die temperature (°C), the hottest sensor | SMC `Tg*` keys (readings outside 5–150 °C dropped) |
| `thermal_pressure` | `nominal`, `moderate`, `heavy`, `trapping`, `sleeping`; `''` when unread | notify state `com.apple.system.thermalpressurelevel` |
| `gpu_w` | GPU power (W), mean over the latest ~1 s window | IOReport `GPU Energy` (Energy Model group) |
| `package_w` | Whole-Mac power (W): SoC, DRAM, SSD, fans | SMC `PD0R` (DC input), polled and averaged over the window; it lags the GPU reading by 1–2 s |

All of it is read unprivileged. On M5 Ultra, IOReport's CPU, ANE and DRAM energy channels stay 0, so IOReport
has no package power; that is why `package_w` comes from `PD0R`.

**Apply the schema before syncing new binaries:** run `tools/clickhouse-apply.sh` (it adds the new columns with
`ADD COLUMN IF NOT EXISTS`). New binaries writing to an old schema lose the new values, or whole batches where the
server refuses unknown fields ("ClickHouse and Grafana", section 10).

**Grafana** (`ops/grafana/leo.json`):

- the TTFT, decode-rate and prefill-rate panels split by `throttle`;
- the **Thermals and quiet hours** row: *Fan speed by host*, *GPU die temperature by host*, *Thermal pressure by
  host*, and *Power vs target over time* (`gpu_w` and `package_w` per host against the throttle target);
- *Prompt tokens served by each tier*: exact restored rows per request from `prefill_chunks` (tails and aliases
  below the block grid included) as memory, SSD and *restored after restart*, the rest *not restored*; *Prefix
  full-block outcomes by tier* counts full 4096-token blocks only;
- the **Prefix SSD persistence and restart reuse** row: *Prefix SSD write backlog per rank* (dirty and spilled
  bytes), *Prefix SSD writes, skips and drops per rank* (counter deltas within each run), *SSD tier at each start,
  by run and rank* (files indexed, compatible, deleted by reason, scan ms, reopened files held and loaded) and
  *Prompt tokens restored after a restart*. Apply ops/clickhouse/leo.sql before the binaries that write these
  columns.

### A/B guard

A performance comparison is valid only when both runs used the same fixed throttle.
`tools/ab-guard.py RUN_DIR_A RUN_DIR_B` reads each run dir's `status.json` and exits 2 unless both have the
same fixed `throttle` (`none` or the same watts). `quiet` is refused, because its target varies with the hour.
`tools/ab-guard.py --expect <watts|none> RUN_DIR` validates a single calibration run. Run it before comparing
benchmarks; the cooperative serve's default `quiet` makes a casual A/B invalid.

### Session tools

- `tools/power-sweep.sh`: the calibration session, ONE `leoctl acquire` on the lock host of about 100 min, with the
  weights resident for at least two more hours: `leoctl acquire --hosts all --timed exclusive --shm attach --timeout 1800
  --duration 7200 -- bash tools/power-sweep.sh "$PWD" <other host's ssh alias>`. It writes
  `<state>/runs/<stamp>-power-session/` (phases `power-none`, `power-<pct>-pct`, `power-prefill-heavy`,
  `power-decode-heavy`, `probe-none`, `probe-low`).
  - It samples both Macs with `leoctl --json thermal --every 2`.
  - Then: 10 min idle; 11 min of unthrottled load; four targets derived from the measured unthrottled GPU power
    (85, 70, 55 and 40 % of it); prefill-heavy and decode-heavy mixes at the 70 % target; the exactness probe;
    5 min cooldown.
  - Every phase is checked with `ab-guard.py --expect`.
- `tools/power-load.py`: the load (`--minutes M --mix alternating|prefill-heavy|decode-heavy`, 16K prefills and
  2048-token decodes) and the deterministic exactness probe (`--probe`).
- `tools/power-report.py SESSION_DIR` reports per target and Mac:
  - steady fan RPM, temperature and thermal state;
  - GPU and package W against the target;
  - decode tok/s and 16K TTFT.

  It labels the Macs "lock host" and "other host". The sweep uses `--derive-targets` to compute the targets from
  the unthrottled phase.

### Measured curve and recommended target

Measured on 2026-12-02 in one calibration session (`tools/power-sweep.sh`; the report is the session dir's
`report.md`), with the tp2-dspark weights, `--decode d5` and the prefix cache off, under the alternating
16K-prefill / 2048-token-decode load of `tools/power-load.py`.

**Method.**

- The targets were 85, 70, 55 and 40 % of **99.4 W**, the higher of the two Macs' steady unthrottled GPU means.
- RPM is the median of the faster fan. GPU W and package W (whole-Mac DC input) are means. All three cover each
  phase's final 5 min (11 min per phase).
- Max °C is the GPU die maximum over the whole phase.
- Decode tok/s and 16K TTFT are client-side medians, shared by both Macs. Decode tok/s counts only full
  2,048-token completions. "vs none" is decode throughput relative to unthrottled.

| Phase | Target (GPU W) | Mac | Fan RPM | GPU W | GPU W − target | Package W | Max °C | Decode tok/s | vs none | 16K TTFT (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| idle | — | host-b | 1,002 | 0.1 | — | 11.0 | 52.4 | — | — | — |
| idle | — | host-a | 1,001 | 0.0 | — | 8.6 | 33.7 | — | — | — |
| unthrottled | none | host-b | 1,860 | 95.6 | — | 223.1 | 78.9 | 188.5 | 100 % | 7.0 |
| unthrottled | none | host-a | 2,254 | 99.4 | — | 227.3 | 82.7 | 188.5 | 100 % | 7.0 |
| 85 % | 85 | host-b | 1,494 | 72.0 | −13.0 | 175.1 | 71.8 | 165.8 | 88.0 % | 11.7 |
| 85 % | 85 | host-a | 1,841 | 74.2 | −10.8 | 173.2 | 73.0 | 165.8 | 88.0 % | 11.7 |
| 70 % | 70 | host-b | 1,339 | 59.6 | −10.4 | 145.6 | 69.8 | 149.3 | 79.2 % | 15.0 |
| 70 % | 70 | host-a | 1,642 | 61.4 | −8.6 | 145.0 | 71.4 | 149.3 | 79.2 % | 15.0 |
| 55 % | 55 | host-b | 1,224 | 47.5 | −7.5 | 122.9 | 68.8 | 125.8 | 66.7 % | 20.0 |
| 55 % | 55 | host-a | 1,413 | 48.7 | −6.3 | 118.9 | 70.1 | 125.8 | 66.7 % | 20.0 |
| 40 % | 40 | host-b | 1,026 | 33.8 | −6.2 | 92.0 | 67.9 | 87.9 | 46.6 % | 28.8 |
| 40 % | 40 | host-a | 1,179 | 34.1 | −5.9 | 87.4 | 69.2 | 87.9 | 46.6 % | 28.8 |
| prefill-heavy | 70 | host-b | 1,323 | 62.4 | −7.6 | 139.2 | 71.3 | 157.2 | 83.4 % | 14.7 |
| prefill-heavy | 70 | host-a | 1,616 | 64.5 | −5.5 | 139.4 | 72.5 | 157.2 | 83.4 % | 14.7 |
| decode-heavy | 70 | host-b | 1,458 | 60.9 | −9.1 | 161.4 | 71.3 | 153.1 | 81.3 % | 14.7 |
| decode-heavy | 70 | host-a | 1,809 | 63.0 | −7.0 | 161.8 | 72.5 | 153.1 | 81.3 % | 14.7 |

**What it shows** (all measured in that session):

- **Baselines.**
  - Idle fans run at about 1,000 RPM on both Macs.
  - Unthrottled load drives host-a to about 2,254 RPM and 99 W GPU (host-b: 1,860 RPM, 96 W).
  - host-a is the louder Mac at every target.
- **Mixed load holds the cap.** At the 70 W target, the prefill-heavy mix (79 % of wall time in prefills) held
  64.5 W on the hotter Mac; the decode-heavy mix (21 %) held 63.0 W.
- **The target is a mean cap, not an instantaneous ceiling.**
  - Single 2 s readings spread widely around the mean: for example P10–P90 of 23–103 W in the prefill-heavy
    phase. A burst can exceed the target; the mean over many seconds stays under it.
  - The achieved mean runs about 6–13 W under the target, about 0.85–0.9×. Fan speed follows the mean, so
    choose the target by the fan RPM it gives, not by its number.
- **Thermal pressure stayed `nominal`** on both Macs in every phase, unthrottled included.
- **Exactness.** The probe at 40 W against unthrottled gave byte-identical tokens and logprob bits for all three
  cases: a 16K greedy prompt, a greedy code prompt and a seeded sampled prompt.

**Recommendation: 55 W.**

- It is a recommendation, not a default: Leo has no default target.
- It is the highest tested target that keeps both Macs within 1.5× idle fan RPM: worst 1,413 RPM on host-a
  against 1,001 idle (1.41×).
- It keeps 67 % of decode throughput (125.8 against 188.5 tok/s). 16K TTFT goes from 7.0 s to 20.0 s.
- 70 W keeps more speed (79 %) but runs host-a at 1,642 RPM (1.64× idle). 40 W is near idle (1,179 RPM) at 47 %
  of the speed.
- To use it, set `[quiet] watts = 55` (and your own `hours`) in leo.toml and sync. For a one-off, run
  `leoctl quiet on --watts 55`.
