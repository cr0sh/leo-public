#!/bin/bash
# The phases of tools/check.sh (see there), run under the single-flight check lock and the timed-run lock it takes.
# Run CPU and GPU nextest groups concurrently. Only a JUnit test timeout may
# retry, once under the same ceiling. Above ten timeouts fail as overloaded.
# A panic, assertion failure, crash or missing result never gets a retry.
# Not for hand use: before anything else it asks tools/check-lock.pl --verify whether it runs under the check lock (or
# nested under acquire or a lease) and refuses otherwise.
set -euo pipefail
entered=$(date +%s)
cd "$(dirname "$0")/.."
state="$(case "${XDG_STATE_HOME-}" in (/*) printf %s "$XDG_STATE_HOME";; (*) printf %s "$HOME/.local/state";; esac)/leo"
perl tools/check-lock.pl --verify "$state/check.lock"

cpu=(leo leoctl leo-check leo-engine leo-lock leo-obs leo-paths leo-quiet leo-server leo-shm)
target=${CARGO_TARGET_DIR:-target}
if [[ "$target" != /* ]]; then target=$PWD/$target; fi
debug=$target/debug
start=${CHECK_T0:-$entered}
queued=${LEO_CHECK_LOCK_WAIT:-0}
summary=()
if [ "$queued" -gt 0 ]; then summary+=("wait for another full check: $queued s"); fi
summary+=("timed-run lock wait: $((entered - start - queued)) s")
work= tools_pid= tools_wait= cargo_pid=

report() {
  trap '' INT TERM HUP
  local end
  # Signal all surviving sessions at once. Their supervisors also detect a killed shell.
  if [ -n "$work" ]; then rm -f "$work/live"; fi
  if [ -n "$cargo_pid" ]; then
    wait "$cargo_pid" || true
    record "$stage_name" "$((SECONDS - stage_start))" stopped
  fi
  if [ -n "$tools_pid" ]; then join_tools stopped || true; fi
  wait || true  # interrupted nextest groups
  if [ -n "$work" ]; then rm -rf "$work"; fi
  end=$(date +%s)
  printf 'check timing:\n' >&2
  printf '  %s\n' "${summary[@]}" >&2
  echo "  timed-run lock held: $((end - entered)) s" >&2
  echo "  whole check: $((end - start)) s" >&2
}
trap report EXIT
trap 'exit 143' INT TERM HUP

record() {
  local note=
  case "$3" in
    0) ;;
    stopped) note=' (stopped)' ;;
    *) note=" (exit $3)" ;;
  esac
  summary+=("$1: $2 s$note")
}

# stage NAME CMD...: runs CMD, records its seconds in the summary, returns its status.
stage() {
  local rc=0
  stage_name=$1 stage_start=$SECONDS
  shift
  "$@" || rc=$?
  record "$stage_name" "$((SECONDS - stage_start))" "$rc"
  return "$rc"
}

stage 'nextest preflight' cargo nextest --version >/dev/null 2>&1 || {
  echo 'check: cargo-nextest is required (0.9.152 or newer): cargo install cargo-nextest --locked' >&2
  exit 1
}
stage fmt cargo fmt --all --check

# Wait on jobs, not foreground commands: Bash otherwise defers a trapped signal until Cargo returns.
# Defer exit across the fork until the EXIT trap can see the new process group.
launch() {
  local slot=$1 kind=$2 interrupted=0
  shift 2
  trap 'interrupted=1' INT TERM HUP
  perl tools/check-session.pl "$$" "$work" "$kind" "$@" &
  printf -v "$slot" %s "$!"
  trap 'exit 143' INT TERM HUP
  if [ "$interrupted" -ne 0 ]; then exit 143; fi
}
join_tools() {
  local rc=0 status elapsed quiet
  tools_wait=${tools_wait:-$SECONDS}
  wait "$tools_pid" || rc=$?
  tools_pid=
  if [ "$rc" -eq 0 ] && { [ ! -s "$work/ready" ] || [ ! -s "$work/tools" ]; }; then
    echo 'check: tool tests exited without reporting completion' >&2
    rc=1
  fi
  status=$rc
  if [ "$rc" -gt 128 ] && [ "${1-}" = stopped ]; then status=stopped; fi
  elapsed=$((SECONDS - tools_start))
  if [ -s "$work/ready" ]; then
    read -r quiet <"$work/ready"
    record 'tools tests, quiet' "$quiet" 0
    if [ -s "$work/tools" ]; then read -r elapsed <"$work/tools"; else elapsed=$((elapsed - quiet)); fi
    record 'tools tests' "$elapsed" "$status"
    summary+=("wait for tools tests: $((SECONDS - tools_wait)) s")
  else
    record 'tools tests, quiet' "$elapsed" "$status"
  fi
  return "$rc"
}

# Bash 3.2 has no wait -n. Poll only our children; wait for the actual status. A tool failure
# exits directly, not through stage, so the interrupted Cargo command isn't reported as the failure.
check_tools() {
  if [ -n "$tools_pid" ] && ! kill -0 "$tools_pid" 2>/dev/null; then join_tools || exit $?; fi
}
prep() {
  local rc=0
  check_tools
  launch cargo_pid cargo "$@"
  while [ -n "$tools_pid" ] && kill -0 "$cargo_pid" 2>/dev/null; do
    check_tools
    sleep .05
  done
  wait "$cargo_pid" || rc=$?
  cargo_pid=
  return "$rc"
}

production_features() {
  prep cargo tree -p leo -e normal,build -f '{p} {f}' --locked >"$work/tree" || return
  if grep -Eq '(^|[[:space:],])test-epoch-pause([,[:space:]]|$)' "$work/tree"; then
    echo 'check: test-epoch-pause is enabled in the production dependency graph' >&2
    return 1
  fi
}

# nextest builds the workspace once. Preserve Cargo's package, cwd and non-test binary
# information so running from the staged paths needs no build under the GPU lock.
store=$target/nextest/check
store_config() {
  mkdir -p "$1" || return
  # nextest's store defaults to workspace/target/nextest even with CARGO_TARGET_DIR.
  # Set it explicitly, keeping all profiles and overrides in .config/nextest.toml.
  python3 -c 'import json, sys; print("[store]\ndir = " + json.dumps(sys.argv[1], ensure_ascii=False))' \
    "${1%/*}" >"$1/store.toml"
}
pin() {
  local what=$1 reason=
  shift
  if [ -z "$local_only" ] && ! prep python3 tools/check-stage.py "--pin-$what" "$peer" "$@" >"$work/pin-reason"; then
    IFS= read -r reason <"$work/pin-reason" || true
    local_only=${reason:-cannot pin $what}
  fi
}
build() {
  store_config "$store" || return
  pin tree
  prep cargo nextest list --workspace --locked --list-type binaries-only --message-format json >"$store/bins.json" || return
  prep cargo metadata --locked --format-version 1 >"$store/cargo.json" || return
  pin build "$store"
  prep cargo nextest list --cargo-metadata "$store/cargo.json" --binaries-metadata "$store/bins.json" \
    --profile check --message-format json >"$store/list.json"
}

# The worker publishes ready once the tests with tight wake-up bounds pass. Run the rest beside
# the serial production and workspace checks (Cargo shares a build lock).
tmp=${TMPDIR:-/tmp}
if [[ "$tmp" != /* ]]; then tmp=$PWD/$tmp; fi
work=$(mktemp -d "${tmp%/}/leo-check.XXXXXXXX")
peer=$work/peer
mkdir "$peer"
local_only=
if [ "${LEO_CHECK_REMOTE-}" = 0 ]; then
  local_only='LEO_CHECK_REMOTE=0'
elif [ -e "$state/check-local" ] || [ -L "$state/check-local" ]; then
  local_only='check-local set'
elif [ "${LEO_LEASE+x}" ] || [ "${LEO_GPU_LOCK-}" = held ] || [ "${LEO_CHECK_LOCK-}" != held ]; then
  local_only='nested under a lease or GPU lock'
fi
: >"$work/live"
tools_start=$SECONDS
launch tools_pid tools python3 tools/check-tools.py "$work"
while [ ! -f "$work/ready" ]; do
  check_tools
  sleep .05
done
stage 'production feature gate' production_features
stage 'leoctl unit tests, production' prep cargo test -p leoctl --lib --locked
stage 'clippy, production' prep cargo clippy -p leoctl -p leo --locked -- -D warnings
stage clippy prep cargo clippy --workspace --all-targets --locked -- -D warnings
stage build build
if [ -n "$tools_pid" ]; then join_tools; fi

cpu_dependencies() {
  local c tree
  for c in "${cpu[@]}"; do
    [ "$c" = leo ] && continue
    tree=$(cargo tree -p "$c" -e normal,dev --prefix none --locked) || return
    if grep -Eq "^leo-(mlx|mlx-sys|model|tp|weights|rank) " <<<"$tree"; then
      echo "check: $c is in the CPU test group but depends on a GPU crate" >&2
      return 1
    fi
  done
}
stage 'CPU dependencies' cpu_dependencies
# The GPU group's executables must stay able to run on either host: tools/gpu-test.sh and the long check keep all tests
# of one that, for instance, holds the workspace path on this host (docs/check-performance.md §4, "Audit").
host_audit() {
  python3 -c 'import json, sys
for name, binary in json.load(sys.stdin)["rust-binaries"].items():
    if name.partition("::")[0] not in sys.argv[1:]:
        print(binary["binary-path"], end="\0")' "${cpu[@]}" <"$store/bins.json" |
    xargs -0 -n 1 -P 8 "$debug/leo-check" audit | { grep -v ': clean$' || true; } >&2 || {
    echo 'check: the GPU test executables above cannot run on the other host' >&2
    return 1
  }
}
stage 'host audit' host_audit
stage 'prepare test fixtures' "$debug/examples/prepare-test-fixtures"
# The human line is for the summary; only a successful, unambiguous status allows the split.
throttle=$(leoctl quiet status --json 2>"$work/quiet" | python3 tools/nextest-report.py --throttle) || throttle=unknown
quiet=$(grep 'throttle' "$work/quiet" || true)
if [ "$throttle" = unknown ]; then quiet=unknown; fi
summary+=("quiet status: ${quiet:-throttle $throttle}")
if [ -z "$local_only" ]; then
  case "$throttle" in
    none) ;;
    [1-9]*) local_only='power throttling on' ;;
    *) local_only='power throttling unknown' ;;
  esac
fi
tests_start=$SECONDS
stage doctests cargo test --workspace --doc --locked
# Each runner inherits the check/timed locks. Only this host's GPU runner inherits
# its GPU holder, which also protects staged paths when check.lock is nested.
peer_store=$target/nextest/check-peer/check
cpu_store=$target/nextest/check-cpu
mkdir -p "$cpu_store"
rm -f "$store/retry-filter" "$cpu_store/retry-filter"
codes=()
share=off

fresh_gpu() {
  rm -f "$1/junit.xml" "$1/metal-gate-waits" "$1/gpu-stats"
}

# Each local invocation restages under a fresh GPU hold, even a recovery or retry.
# The holder picks one to three slots. A heavier test runs alone.
launch_gpu() {
  local dest=$1 suffix=$2 filter=$3
  launch gpu_pid nextest env LEO_CHECK_GPU_STATS="$dest$suffix/gpu-stats" "$debug/leo-check" gpu-lock bash -euc '
    dir=$1 store=$2 dest=$3 warmup=$4 suffix=$5 filter=$6
    shift 6
    TIMEFORMAT="GPU staging: %3R s"
    time python3 tools/check-stage.py "$dir" "$warmup" "$@" <"$store/bins.json" >"$dest/staged.json"
    if [ -z "$suffix" ]; then
      TIMEFORMAT="GPU warmup: %3R s"
      time "$dir/warm-test-gpu" --workers "$LEO_GPU_SLOTS"
    fi
    export LEO_METAL_GATE_WAITS="$dest$suffix/metal-gate-waits"
    exec cargo nextest run --cargo-metadata "$store/cargo.json" --binaries-metadata "$dest/staged.json" \
      --test-threads "$LEO_GPU_SLOTS" \
      --tool-config-file "leo-check:$dest/store.toml" --profile "check$suffix" --status-level fail -E "$filter"
  ' -- "$state/check-bin" "$store" "$dest" "$debug/examples/warm-test-gpu" "$suffix" "$filter" "${cpu[@]}"
}

# A separate session for each group. An interrupt stops them all, a test failure does not.
run_groups() {
  local suffix=$1 cpu_filter=$2 gpu_filter=$3 reserved=${4-}
  local cpu_pid= gpu_pid= peer_pid= cpu_rc=0 gpu_rc=0 peer_rc=0 rc reason
  mkdir -p "$store$suffix" || return
  rm -f "$cpu_store$suffix/junit.xml" || return
  fresh_gpu "$store$suffix" || return
  if [ -n "$reserved" ]; then
    mkdir -p "$peer_store" || return
    launch peer_pid peer "$peer/leo-check" routine --store "$store" --work "$peer"
    gpu_filter="$gpu_filter and not $reserved"
  fi
  if [ -n "$cpu_filter" ]; then
    launch cpu_pid nextest cargo nextest run --cargo-metadata "$store/cargo.json" \
      --binaries-metadata "$store/bins.json" --tool-config-file "leo-check:$store/store.toml" \
      --profile "check-cpu$suffix" --status-level fail -E "$cpu_filter"
  fi
  if [ -n "$gpu_filter" ]; then launch_gpu "$store" "$suffix" "$gpu_filter"; fi
  if [ -n "$cpu_pid" ]; then wait "$cpu_pid" || cpu_rc=$?; cpu_pid=; fi
  if [ -n "$gpu_pid" ]; then wait "$gpu_pid" || gpu_rc=$?; gpu_pid=; fi
  if [ -n "$peer_pid" ]; then wait "$peer_pid" || peer_rc=$?; fi
  codes+=("$cpu_rc" "$gpu_rc")
  # 100 is nextest's test-failed status; reconcile the failures with JUnit.
  for rc in "$cpu_rc" "$gpu_rc" "$peer_rc"; do
    if [ "$rc" -ne 0 ] && [ "$rc" -ne 100 ]; then return "$rc"; fi
  done
  if [ -n "$reserved" ]; then
    # Only a successful controller with an explicit no-result decision permits
    # recovery. In particular, exit 75 is not evidence that no tests ran.
    if [ -e "$peer/local" ]; then
      if [ "$peer_rc" != 0 ] || [ ! -s "$peer/local" ] || [ -e "$peer/junit.xml" ] || \
         [ -e "$peer/metal-gate-waits" ] || [ -e "$peer/gpu-stats" ] || [ -e "$peer/slow" ]; then
        echo 'check: inconsistent peer recovery decision' >&2
        return 1
      fi
      reason=$(cat "$peer/local") || return
      summary+=("GPU peer: local recovery ($reason)")
      share=recovery
      store_config "$peer_store" || return
      launch_gpu "$peer_store" "" "$reserved"
      wait "$gpu_pid" || peer_rc=$?
      if [ "$peer_rc" -ne 0 ] && [ "$peer_rc" -ne 100 ]; then return "$peer_rc"; fi
    else
      mv "$peer/junit.xml" "$peer/metal-gate-waits" "$peer/gpu-stats" "$peer_store/" || return
      share=peer
      summary+=("GPU peer: used")
      if [ -s "$peer/slow" ]; then summary+=("WARNING: $(cat "$peer/slow")"); fi
    fi
    codes+=("$peer_rc")
  fi
  python3 tools/nextest-report.py "$target/nextest" "${cpu[*]}" "$share" "${codes[@]}" >&2
}

tests() {
  local filter="package(/^($(IFS='|'; echo "${cpu[*]}"))$/)" cpu_retry= gpu_retry=
  local reserved=
  fresh_gpu "$peer_store" || return
  if [ -e "$state/check-local" ] || [ -L "$state/check-local" ]; then local_only='check-local set'; fi
  if [ -z "$local_only" ]; then
    reserved=$(python3 tools/nextest-report.py --split "$target/nextest") || return
    if [ -z "$reserved" ]; then local_only='no matching model tests'; fi
    printf %s "$reserved" >"$peer/filter" || return
  fi
  if [ -n "$local_only" ]; then summary+=("GPU peer: not used ($local_only)"); fi
  run_groups "" "$filter" "not $filter" "$reserved" || return
  if [ -s "$cpu_store/retry-filter" ]; then cpu_retry=$(cat "$cpu_store/retry-filter") || return; fi
  if [ -s "$store/retry-filter" ]; then gpu_retry=$(cat "$store/retry-filter") || return; fi
  if [ -n "$cpu_retry$gpu_retry" ]; then run_groups -retry "$cpu_retry" "$gpu_retry"; fi
}
rc=0
stage 'tests, nextest (including staging, warmup, GPU lock wait)' tests || rc=$?
summary+=("test phase (doctests + staging + warmup + nextest including waits): $((SECONDS - tests_start)) s")
exit "$rc"
