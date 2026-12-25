#!/bin/bash
# Run only tests marked #[ignore = "check-long: <reason>"] in the workspace.
# CPU tests use nextest; GPU tests use libtest, distributed when the peer qualifies.
# Keep the timed-run lock shared for the whole check. Scoped grants use --timed none;
# a local fallback relies on the tests' own GPU lock (or their enclosing grant).
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}"
if ! cargo nextest --version >/dev/null 2>&1; then
  echo 'check-long: cargo-nextest is required (cargo nextest --version failed)' >&2
  exit 1
fi

long_check() {
  local start=$SECONDS
  local cpu=(leo leoctl leo-check leo-engine leo-lock leo-obs leo-paths leo-quiet leo-server leo-shm)
  local cpu_in=() cpu_out=() excludes=() c
  for c in "${cpu[@]}"; do cpu_in+=(--include "$c"); cpu_out+=(--exclude "$c"); excludes+=(--exclude "$c"); done
  work=$(mktemp -d)
  cpu_pid=
  cleanup() {
    if [ -n "$cpu_pid" ]; then
      kill -TERM -- "-$cpu_pid" 2>/dev/null || kill -TERM "$cpu_pid" 2>/dev/null || true
      wait "$cpu_pid" || true
    fi
    rm -rf "$work"
  }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'exit 129' HUP

  local scan=tools/check-long-filter.py cpu_count gpu_count cpu_filter
  python3 "$scan" libtest >"$work/selection.json"
  python3 "$scan" libtest --selection "$work/selection.json" "${cpu_in[@]}" >"$work/cpu.json"
  python3 "$scan" libtest --selection "$work/selection.json" "${cpu_out[@]}" >"$work/gpu.json"
  cpu_count=$(python3 "$scan" count --selection "$work/cpu.json")
  gpu_count=$(python3 "$scan" count --selection "$work/gpu.json")
  if [ "$((cpu_count + gpu_count))" -eq 0 ]; then
    echo 'check-long: no tests selected' >&2
    return 1
  fi

  if [ "$gpu_count" -gt 0 ]; then
    cargo build --locked -p leo --bin leo-check
    # A subsequent cargo command can replace this binary with another feature build.
    cp -p "${CARGO_TARGET_DIR:-target}/debug/leo-check" "$work/leo-check"
  fi
  if [ "$cpu_count" -gt 0 ]; then
    cpu_filter=$(python3 "$scan" nextest --selection "$work/cpu.json")
    cargo nextest list --workspace --locked --profile long --run-ignored only -E "$cpu_filter" \
      --message-format json >"$work/cpu-list.json"
    python3 "$scan" verify-nextest --selection "$work/cpu.json" <"$work/cpu-list.json"
    echo "check-long: $cpu_count selected CPU tests verified against nextest's ignored list"
    # An independent process group lets cleanup signal the tests as well as cargo.
    perl -MPOSIX -e 'defined POSIX::setsid() or die "setsid: $!"; exec @ARGV or die "exec: $!"' \
      cargo nextest run --workspace --locked --profile long --run-ignored only -E "$cpu_filter" \
      >"$work/cpu.log" 2>&1 &
    cpu_pid=$!
  fi

  local gpu_rc=0 cpu_rc=0
  if [ "$gpu_count" -gt 0 ]; then
    "$work/leo-check" gpu-group --selection "$work/gpu.json" --work "$work" "${excludes[@]}" || gpu_rc=$?
  fi
  if [ -n "$cpu_pid" ]; then
    wait "$cpu_pid" || cpu_rc=$?
    cpu_pid=
    echo '== long tests of the CPU-group crates =='
    cat "$work/cpu.log"
  fi
  if [ "$gpu_rc" -ne 0 ]; then return "$gpu_rc"; fi
  if [ "$cpu_rc" -ne 0 ]; then return "$cpu_rc"; fi
  echo "check-long: passed in $((SECONDS - start)) s"
}
export -f long_check
lock="$(case "${XDG_STATE_HOME-}" in (/*) printf %s "$XDG_STATE_HOME";; (*) printf %s "$HOME/.local/state";; esac)/leo/timed.lock"
mkdir -p "${lock%/*}"
exec perl tools/timed-lock.pl "$lock" bash -euo pipefail -c long_check
