#!/bin/bash
# The full check (run it before every merge): format, lint, tests. Run on the build host.
# One full check at a time per host: it first takes the single-flight lock check.lock in Leo's state dir exclusively
# (tools/check-lock.pl). When another check holds it, this one is refused at once (exit 75) with the holder's pid,
# directory and start; LEO_CHECK_WAIT=1 queues it instead (an automatic checker runs `LEO_CHECK_WAIT=1 tools/check.sh`).
# A check refused or queued there holds nothing else yet. A check under acquire or a lease takes nothing there, and one
# run while the timed-run lock, a GPU lock or a lease is held never waits there (refused instead).
# Then all of it, builds included, holds the timed-run lock shared (tools/timed-lock.pl, docs/ops.md §3): it waits
# while a `leoctl acquire` run waits or runs, and runs wait for it. Under acquire it takes nothing.
# Lock order: check, timed, GPU.
# Under those locks tools/check-run.sh checks formatting and runs time-sensitive tool tests, then the other tool
# tests alongside serial Cargo checks and build. Audits, fixtures, doctests and parallel CPU and GPU nextest groups
# follow. Beside resident weights one share can run on the peer if immediately available. Each GPU group runs
# under its own leo-check gpu-lock, with up to three slots as memory permits (docs/ops.md §3). Retry only timeouts,
# locally, once; more than ten timeouts across all groups fail as overload without retries.
# LEO_CHECK_REMOTE=0 or <state>/check-local disables the split. Two-host integration stays in check-long.sh.
# The end of the output lists stage, timed-lock and whole-check timings and the slowest individual tests.
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}"
export CHECK_T0
CHECK_T0=$(date +%s)
lock="$(case "${XDG_STATE_HOME-}" in (/*) printf %s "$XDG_STATE_HOME";; (*) printf %s "$HOME/.local/state";; esac)/leo/timed.lock"
mkdir -p "${lock%/*}"
exec perl tools/check-lock.pl "${lock%/*}/check.lock" perl tools/timed-lock.pl "$lock" bash tools/check-run.sh
