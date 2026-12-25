# Leo — Rust + MLX TP inference runtime (DeepSeek-V4.1-Flash-1214 on two Mac Studio M5 Ultra over TB5 RDMA)
Design and interfaces: docs/design.md. Operations: docs/ops.md.

The two Macs: host-a is rank 0 (HTTP server); host-b is rank 1, the build host and the lock host. Host names,
addresses, SSH aliases and paths are not in the repo: they live in your leo.toml (`[[hosts]]`, `lock_host`;
leo.example.toml is the template).

## Build and check
- Cargo dependencies: plain version requirements; the committed Cargo.lock fixes the versions, so build with
  `--locked`. MLX 0.33.0 built from the pinned source by build.rs
  (leo-mlx-sys; static, cached in ~/.cache/leo/mlx, no other version). Its mlx.metallib is embedded in every
  MLX-linking binary and loaded from memory by a small documented build-time patch (crates/leo-mlx-sys/mlx-patches);
  the other patches add opt-in Metal and JACCL trace hooks and the prefill probe's stage hook, keep the prefill
  router's FP32 matmul dispatch, bound JACCL mesh stalls and let a one-row logits gather take both links.
  There are no runtime MLX files. The MLX-linking debug targets grow each worktree's target/ by about 13 GB.
- Check: tools/check.sh on the build host before every merge. Requires cargo-nextest ≥ 0.9.152
  (`cargo install cargo-nextest --locked`). Format, tools tests, production feature gate, leoctl unit tests without
  test features, clippy -D warnings, build, prepare fixtures, doctests, then parallel CPU and GPU nextest groups
  (GPU staging and warm-up under the lock). Each nextest test gets 5 s including startup and loading, but not a
  GPU test's wait for the Metal cache gate (docs/check-performance.md §1, "Own time"). The script
  retries timeouts only, once under the same ceiling; over ten
  timeouts fail as overload without retry. Never retry an assertion, panic or crash. One full check at a time per host
  (<state>/check.lock, tools/check-lock.pl): while another runs it is refused at once (exit
  75, naming the holder); LEO_CHECK_WAIT=1 queues it instead, which an automatic checker uses. tools/check-run.sh
  refuses to run outside it.
- Standalone focused GPU tests: on the build host use `tools/gpu-test.sh -p leo-model --lib kernels::moe_grouped`
  (or `-p PACKAGE --test NAME FILTER`). With a committed epoch it queues for one eligible host, preferring the
  peer when both are free (no 5 s ceiling). Leave `--host NAME` off unless inputs are host-specific.
  `tools/gpu-test.sh --eligibility DIR...` checks worktrees without running tests (docs/check-performance.md §8).
- Short vision gate: tools/check-vision.sh (fmt, clippy, the vision-facing CPU crates, vision tests; docs/check-performance.md §9). Not a substitute for tools/check.sh.
- Long check: tools/check-long.sh runs exactly the workspace's #[ignore = "check-long: <reason>"] tests, including
  full reference replays and multi-process integration tests. Other ignored tests stay out. CPU crates use nextest's
  long profile. Run it before a hardware session and with changes that touch the model math.
- The routine check can run independent GPU tests on both hosts beside resident weights (docs/check-performance.md
  §1). It tries the peer once, without waiting. No epoch, unknown readiness or a busy peer: local. To keep it local
  use LEO_CHECK_REMOTE=0 or create <state>/check-local on the build host, also for automatic checks.
- Two-host integration tests live in check-long only (§4). Its leo-check gpu-group verifies the selection and runs
  libtest chunks under separate scoped grants (`leoctl acquire --hosts <host> --timed none`). It needs a committed
  epoch, the same synced build and seeded fixtures (`target/debug/leo-check seed-fixtures --host host-a`).
  No epoch: same selection locally. Unknown state: fail closed. A delivered failure is never replaced by a rerun.
- Paths (crates/leo-paths, XDG; the shared signal, ssh, atomic-write, `[[hosts]]` and install.txt code is there
  too): config ${XDG_CONFIG_HOME:-~/.config}/leo/leo.toml (`--config`/LEO_CONFIG;
  leo.example.toml is the template); data ${XDG_DATA_HOME:-~/.local/share}/leo (reference bundles, workloads,
  prefix cache, shm manifests, the reduced test model); state ${XDG_STATE_HOME:-~/.local/state}/leo (runs,
  launch.json, service.json, quiet.json, install.txt, the guarded names `lock` and `dfly2-lock`, gpu.lock,
  timed.lock and the lease directories). Below, <data> and <state> are those dirs.
- In the routine check each process gets **one** GPU turn, even if a focused run allows more. Hold it around
  every case or split the cases into separate tests.
- GPU tests take leo_mlx::test::gpu_lock() (or gpu_lock_for(peak_bytes) for a heavy one). The first call holds
  <state>/gpu.lock until the test process exits. Under a grant, tests verify ownership and nest
  on gpu.lock.run; LEO_GPU_LOCK=held alone is refused. One GPU test process per host for cargo test, tools/gpu-test.sh
  and check-long. Wait only for the lock (message every minute; LEO_GPU_LOCK_TIMEOUT seconds, default 3600),
  never for memory: a segment's users may be queued behind the test. Check peak + 24 GB at each turn and fixture
  load, even under a parent's hold. Admitted focused runs report a refusal as not run and continue serially.
  Only the routine check under leo-check gpu-lock allows concurrency: a proven outer exclusive lock, one to three 32 GB
  slots, chosen from the memory available at its start (57 GB for one, 121 for two, 185 for three; one beside a
  resident segment). A test starts only with all the run's slots, or its larger declared peak, available above the
  24 GB floor + 1 GB: 57, 89 or 121 GB. When short, it gives the cached fixtures back to the kernel and rereads for at
  most 1 s, then the run stops (docs/check-performance.md §1); it never waits for memory someone must release. Each
  process reserves at least one slot by flock until exit; include fixtures, round up and set threads-required in
  .config/nextest.toml for heavier tests. Insufficient slots fail at once.
  Aim for ≤1.7 s alone for model tests (about twice that beside two others, more under load). Never bypass the lock:
  on 2026-12-10 two leo-model processes at 54 and 50 GB helped exhaust wired memory and panic the host (docs/ops.md §3).
  Reference bundles live in <data>/<kind>/<sha>
  per tests/refs.lock; the reduced model is <data>/models/dsv41-reduced/tp2-random (leo_paths::reduced_model()), the
  real model's metadata <data>/models/flash-1017 (model_meta()) and the test draft <data>/models/test-draft
  (test_draft()). Derived fixtures: ${XDG_CACHE_HOME:-~/.cache}/leo/test-fixtures (docs/check-performance.md §3).
  Missing data fails, never skips. Two-Mac and timing tests are #[ignore] and run under leoctl acquire.
- Build on the build host only (the other Mac needs no compiler). One executable, `leo` (crate `leo`), holds the three
  tools; `leo-rank`, `leo-shmd` and `leoctl` are relative symlinks to it in the same dir, dispatched by argv[0]. Install
  with tools/install.sh (`cargo install` of crates/leo into ~/.cargo/bin, plus the alias symlinks; never
  `cargo uninstall` the old leo-rank/leo-shm/leoctl packages, which deletes the aliases); `leoctl sync` copies `leo`
  and the config to the other host, refreshes the aliases there and records each host's paths (install.txt); edit the
  config, then sync. The build id is leo's sha256, so any tool change (leoctl too) is a new build. Launches refuse
  (exit 4) when the hosts' builds differ or changed since the sync. CARGO_BUILD_JOBS=6.

## Code
- Simple, reviewable code, one path per feature. No dead variants, knobs or flags for old paths.
- kernels/omlx/ and crates/leo-mlx-sys/cpp/omlx/ are verbatim copies of oMLX sources (their PROVENANCE.md and
  LICENSE); any change is its own commit saying why. A header several kernels share is stored once, in the tree's
  `headers/`; no file is shared between kernels/omlx/ and kernels/fused/. kernels/fused/ and the
  kernels/manifest*.json census were generated once by an earlier internal tool and are now maintained here by hand:
  keep a manifest's sha256 and call arguments in step with its source (docs/kernels.md).
  crates/leo-mlx-sys/cpp/tp/ is Leo's own C++ and Metal.
- `kernels/leo/` holds ported or hand-written kernels outside the census; edit them by hand. A ported kernel's
  subdirectory has a `PROVENANCE.md` (upstream file, sha256, licence, list of changes).
- Shapes come from Collective::size(); don't hard-code TP=2 where it is cheap not to.
- The interfaces in docs/design.md section 4 have no unused methods; a change to them says why and updates that
  section.

## Exactness
- Allowed: fusion, reordering, tiling, chunking. Never lower precision or add quantization beyond the checkpoint.
  Rank 0 and rank 1 must always be bit-identical.
- Each stage is tested one-Mac against the reduced-model references (Cache::compare, Identity collective). The
  prefill attention of the window-only layers 0-1 (on the tensor unit, fp16 softmax weights where stock rounds to
  bf16) is checked within recorded tolerances instead of byte for byte (docs/kernels.md).
- Gate: on the lock host with 1214 resident and matching builds, run
  `leoctl acquire --hosts all --timed exclusive --shm attach --timeout 1800 --duration 300 -- leoctl run -- regression`.
  Compare against the known-good Leo baseline pinned in tests/refs.lock (docs/design.md section 5). Changing the
  thresholds or replacing a baseline requires a design decision; see docs/ops.md section 5 for recording.
- Report measured numbers with their date and method; mark estimates.

## Operations (two Macs)
- Rank 0 runs on host-a, rank 1 on host-b; two TB5 cables (en4 and en3), each with an address on both Macs. JACCL
  stripes collectives ≥ 258,560 bytes per rank (one row of its logits) across rdma_en4 + rdma_en3; smaller messages use
  en4. TpAllSum takes the same devices, one link each (its QP + a keep-alive QP): en4 carries LL messages (the fused
  kernels, sums below TPC_DENSE_MIN rows, 2/5 of larger sums' rows), en3 dense ones (the other rows). Six QPs per Mac:
  3 on en4 and 3 on en3 (per-device limit 3), so one runtime launch at a time. Use the en4 aliases from leo.toml and
  `ssh <host-a alias>`; never link-local IPs. The en3 aliases are lost on reboot (docs/ops.md section 1 has the commands).
- Leo uses scoped leases. No epoch: only `epoch`, `sync`, `stop`, `status`, `quiet` and `thermal` work.
  Bootstrap: install, edit leo.toml, sync, `leoctl epoch plan`, `leoctl epoch begin --frozen`, hold, serve.
  The freeze is required; see docs/leases.md sections 6 and 7. Never edit or remove a guard by hand.
- Every timed or two-Mac run: `leoctl acquire --hosts all --timed exclusive --timeout S --duration S -- <cmd>`
  on the lock host, adding `--shm attach` for resident weights. Hold it only for the run. A GPU test already
  running finishes first (the wait counts against `--timeout`); new ones wait for the lease. `leoctl hold`
  takes the timed and GPU locks at admission until both parts are claimed, not for the fill or residency.
- `leoctl acquire` preempts cooperative `leoctl serve` automatically; a `--no-preempt` service instead makes it wait.
- Checks hold `timed.lock` shared; timed leases take it exclusively. Lock order: check, timed, GPU.
  A waiting timed-exclusive lease stops new checks at the timed gate. A nested check verifies its inherited
  timed lock under the lease. A check is not queued for `check.lock` while holding timed, GPU or a lease.
  Never start a daemon or queue for a lease under `tools/timed-lock.pl`; `leoctl status` names possible holders.
  See docs/ops.md section 3 and docs/leases.md section 13.4.
- Weights come from the resident segment (leoctl hold), converted by leo-shm::hf from the pinned HF snapshot on host-a
  (leo.toml hf_snapshot; metadata dir model_dir, Engram at engram_dir); never load a second copy while one is resident.
- Keep >= 24 GB available on the lock host (the server's own floor is leo.toml's `[memory] floor_gb`, default 16). Every
  GPU spin is bounded. Never use stock mlx.launch.
- Never kill processes by pattern (`pkill`, `killall`, `pkill -f`); stop the PIDs you started, and Leo ranks with
  `leoctl stop`.
- After a reboot, set `sudo sysctl iogpu.disable_wired_collector=1` on both Macs (docs/ops.md); leoctl run/serve
  warn when it is off.
- Run output: <state>/runs/<UTC stamp>-<label>/ (both ranks' logs, command, git rev).

## Merging
- Keep each change one reviewable merge; split larger work so later changes can build on merged pieces early.
  Rebase onto main often and before merging; keep commits small. Merge working increments, not finished features.
- New shared dependencies go in the root Cargo.toml [workspace.dependencies]. On a Cargo.lock conflict,
  take main's lock file and let cargo re-resolve (`cargo update -w` with --locked off), then rerun the check.
- Do everything you can on one Mac before taking the hardware.
