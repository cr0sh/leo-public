#!/bin/bash
# This focused path uses libtest on either host, not the routine check's nextest time limit.
# Focused GPU tests: one test target of one package, queued through the scoped lease admission and run on whichever
# eligible Mac it is granted (docs/check-performance.md). Run it on the build host, from any directory:
#   tools/gpu-test.sh [--host NAME] [--timeout S] -p PACKAGE (--lib | --test NAME) [FILTER] [-- LIBTEST-ARGS]
# e.g. tools/gpu-test.sh -p leo-model --lib kernels::moe_grouped
# Use --host only for inputs that exist on just one host.
# With no lease epoch it runs `cargo test <the same arguments>` here, as before. It builds leo-check (package leo's
# internal second executable) first; that executable runs the rest (crates/leo-check/src/focus.rs).
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}"
state="$(case "${XDG_STATE_HOME-}" in (/*) printf %s "$XDG_STATE_HOME";; (*) printf %s "$HOME/.local/state";; esac)/leo"
build=(cargo build --locked -q -p leo --bin leo-check)
if [ "${LEO_LEASE+x}" ]; then
  # Never take timed after a GPU. The lease must verify *and* hold this host.
  if ! leoctl --json lease verify </dev/null | python3 -c '
import json, sys
sys.exit(not any(e["event"] == "lease" and e["host"] in e["hosts"] for e in map(json.loads, sys.stdin)))'; then
    echo 'gpu-test: not run: cannot verify an enclosing lease of this host' >&2
    exit 75
  fi
# Only a proven absent journal rules out a committed epoch here. leo-check checks the full state.
elif ! perl -e 'exit(!lstat($ARGV[0]) && $!{ENOENT} ? 0 : 1)' "$state/epoch/journal"; then
  if [ "${LEO_TIMED_LOCK-}" = held ]; then
    echo 'gpu-test: not run: parent holds timed.lock without a lease; even a shared hold can deadlock with a queued timed-exclusive request. Release it around the focused call.' >&2
    exit 75
  fi
  build=(perl tools/timed-lock.pl "$state/timed.lock" "${build[@]}")
fi
# Only the build inherits the shared fd and marker. leo-check protects its own preparation.
"${build[@]}"
exec "${CARGO_TARGET_DIR:-target}/debug/leo-check" test "$@"
