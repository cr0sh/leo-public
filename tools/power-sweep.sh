#!/bin/bash
# Power and fan calibration: ONE acquired run on the lock host, with the tp2-dspark weights resident.
# Ensure the standing hold has at least two hours left on its TTL.
# Beforehand: apply the ClickHouse schema, pass tools/check.sh and tools/check-long.sh,
# and build release binaries in this worktree for leoctl sync (see docs/ops.md).
#   leoctl acquire --hosts all --timed exclusive --shm attach --timeout 1800 --duration 7200 -- \
#     bash tools/power-sweep.sh "$PWD" <ssh alias of the other host>
# About 100 min: 10 min idle, 7 x 11 min load (baseline, four targets, two load mixes),
# two short exactness probes, 5 min cooldown and launch/sync time.
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo 'usage: tools/power-sweep.sh <worktree> <ssh alias of the other host (leo.toml [[hosts]] ssh)>, under leoctl acquire (see the script header)' >&2
  exit 2
fi
# shellcheck source=tools/text-only-args.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/text-only-args.sh"
# shellcheck source=tools/session-lease.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/session-lease.sh"
cd "$1"
REMOTE=$2
L=$(command -v leoctl) || { echo 'no leoctl on PATH (tools/install.sh)' >&2; exit 1; }
LEASE=$(session_lease "$L" "--timeout 1800 --duration 7200 -- bash tools/power-sweep.sh $PWD $REMOTE") || exit 2
DATA=$(case "${XDG_DATA_HOME-}" in (/*) printf %s "$XDG_DATA_HOME";; (*) printf %s "$HOME/.local/share";; esac)/leo
STATE=$(case "${XDG_STATE_HOME-}" in (/*) printf %s "$XDG_STATE_HOME";; (*) printf %s "$HOME/.local/state";; esac)/leo
S=$STATE/runs/$(date -u +%Y%m%dT%H%M%SZ)-power-session
mkdir "$S"
printf '%s\n' "$LEASE" > "$S/lease.jsonl"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE")
SERVE_PID= LO_PID= HI_SSH_PID= HI_PID=

step() { echo "== $* $(date -u +%FT%TZ)" | tee -a "$S/summary.txt"; }
fail() { echo "$*; see $S" >&2; exit 1; }
bounded() { perl -e 'alarm shift; exec @ARGV or die "exec: $!"' "$@"; }
# Read only complete schema-v1 events from leoctl stdout, never human logs on stderr.
event_value() {
  python3 -c '
import json, sys
path, field, *matches = sys.argv[1:]
filters = dict(pair.split("=", 1) for pair in matches)
with open(path) as events:
    for line in events:
        if not line.endswith("\n"):
            break
        row = json.loads(line)
        if row.get("schema") == 1 and all(row.get(k) == v for k, v in filters.items()):
            print(row[field])
            break
' "$@"
}

# segment_expiry GENERATION: the Unix second the resident segment's TTL ends (a few seconds early, never late). No
# leoctl command shows it under a lease, so read the hold's own run dir: its name has the UTC time the hold was
# admitted, and the lock host's holder logged the TTL left when it started, a little later.
segment_expiry() {
  python3 - "$STATE/runs" "$1" <<'PY'
import calendar, json, pathlib, sys, time
runs, generation = pathlib.Path(sys.argv[1]), sys.argv[2]
for log in runs.glob("*-hold-*/holder-lo.jsonl"):
    admitted = calendar.timegm(time.strptime(log.parent.name.split("-")[0], "%Y%m%dT%H%M%SZ"))
    for line in log.read_text().splitlines():
        if generation in line and '"ready"' in line:
            print(admitted + int(json.loads(line)["ttl_s"]))
            sys.exit()
PY
}

# Stop this invocation's launcher by PID rather than sweeping ranks with `leoctl stop`.
# The launcher terminates and verifies the ranks it started; we never signal ranks ourselves.
stop_serve() {
  local code=0
  kill -TERM "$SERVE_PID" 2>/dev/null || return 1
  for _ in $(seq 1 60); do
    kill -0 "$SERVE_PID" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$SERVE_PID" 2>/dev/null; then return 1; fi
  wait "$SERVE_PID" || code=$?
  SERVE_PID=
  exec 3>&-
  rm -f "$PHASE/serve.stdin"
  [ "$code" -eq 143 ]
}

stop_thermal() {
  if [ -n "$HI_SSH_PID" ] && kill -0 "$HI_SSH_PID" 2>/dev/null; then
    if [ -n "$HI_PID" ]; then
      bounded 15 "${SSH[@]}" kill -TERM "$HI_PID" >> "$S/thermal-hi.err" 2>&1 || true
    fi
    kill -TERM "$HI_SSH_PID" 2>/dev/null || true
  fi
  if [ -n "$HI_SSH_PID" ]; then wait "$HI_SSH_PID" 2>/dev/null || true; fi
  if [ -n "$LO_PID" ]; then kill -TERM "$LO_PID" 2>/dev/null || true; fi
  if [ -n "$LO_PID" ]; then wait "$LO_PID" 2>/dev/null || true; fi
  LO_PID= HI_SSH_PID= HI_PID=
}

cleanup() {
  rc=$?
  trap - EXIT
  if [ -n "$SERVE_PID" ]; then stop_serve || true; fi
  stop_thermal
  echo "exit=$rc session=$S" | tee -a "$S/summary.txt"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

step prerequisites
expiry=$(segment_expiry "$(event_value "$S/lease.jsonl" generation event=lease)")
case "$expiry" in ''|*[!0-9]*) fail "No hold record in $STATE/runs/*-hold-*/holder-lo.jsonl gives the resident segment's expiry" ;; esac
[ $((expiry - $(date +%s))) -ge 7200 ] || fail 'Resident segment expires before the full calibration can finish'
[ -s "$DATA/workloads/workloads.jsonl" ] || fail 'Missing workloads.jsonl'
tools/link-aliases.sh "$PWD/target/release" || fail 'No usable target/release/leo (cargo build --release -p leo)'
[ -L "$L" ] && [ "$(readlink "$L")" = leo ] || fail "$L is not an alias symlink to leo (an install from before the multicall executable): run the first migration first (tools/install.sh, then leoctl sync in an acquire; docs/ops.md section 2)"
git rev-parse HEAD > "$S/git-rev.txt"
git status --short >> "$S/git-rev.txt"
cp "$STATE/install.txt" "$S/install-before.txt"
step sync
bounded 600 env PATH="$PWD/target/release:$PATH" "$L" sync > "$S/sync.log" 2>&1 || fail 'Sync failed'
cp "$STATE/install.txt" "$S/install-after.txt"
bounded 30 "$L" status > "$S/status-before.txt" 2>&1
{
  echo "lo=$(sysctl -n iogpu.disable_wired_collector)"
  echo "hi=$(bounded 15 "${SSH[@]}" sysctl -n iogpu.disable_wired_collector)"
} > "$S/collector.txt"
grep -qx 'lo=1' "$S/collector.txt" && grep -qx 'hi=1' "$S/collector.txt" || fail 'Wired collector is not disabled on both Macs'
# A preempted cooperative supervisor still binds its public port. Use a separate local
# forward, as its own launcher child does; the printed ready URL identifies our instance.
PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')

step thermal
# Each sampler is bounded on its own host. The remote shell publishes its PID then execs,
# so the shell, alarm wrapper and remote sampler are the same PID.
perl -e 'alarm shift; exec @ARGV or die "exec: $!"' 7200 "$L" --json thermal --every 2 \
  > "$S/thermal-lo.jsonl" 2> "$S/thermal-lo.err" &
LO_PID=$!
echo "$LO_PID" > "$S/thermal-lo.pid"
"${SSH[@]}" 'echo "thermal_pid=$$" >&2; exec perl -e '\''alarm shift; exec @ARGV or die "exec: $!"'\'' 7200 "$(sed -n -e "s/^file leoctl [^ ]* [^ ]* [^ ]* //p" -e "s/^file leo [^ ]* [^ ]* [^ ]* \(.*\)leo\$/\1leoctl/p" "${XDG_STATE_HOME:-$HOME/.local/state}/leo/install.txt")" --json thermal --every 2' \
  > "$S/thermal-hi.jsonl" 2> "$S/thermal-hi.err" &
HI_SSH_PID=$!
echo "$HI_SSH_PID" > "$S/thermal-hi-ssh.pid"
for _ in $(seq 1 20); do
  HI_PID=$(awk -F= '/^thermal_pid=[1-9][0-9]*$/ {print $2; exit}' "$S/thermal-hi.err")
  if [ -n "$HI_PID" ] && [ -s "$S/thermal-lo.jsonl" ] && [ -s "$S/thermal-hi.jsonl" ]; then break; fi
  sleep 1
done
[ -n "$HI_PID" ] && [ -s "$S/thermal-lo.jsonl" ] && [ -s "$S/thermal-hi.jsonl" ] || fail 'Thermal samplers did not start'
echo "$HI_PID" > "$S/thermal-hi.pid"

step 'idle baseline (10 min)'
date +%s > "$S/idle.txt"
sleep 600
date +%s >> "$S/idle.txt"

serve() {
  local label=$1 level=$2
  step "$label throttle=$level"
  PHASE=$S/$label
  mkdir "$PHASE"
  # --forward-port enables the supervisor child's EOF watchdog. Own its stdin writer
  # so it doesn't see an immediate EOF from Bash's background /dev/null input.
  mkfifo "$PHASE/serve.stdin"
  exec 3<> "$PHASE/serve.stdin"
  "$L" --json serve --label "$label" --throttle "$level" --forward-port "$PORT" \
    -- $(text_only_args "$PWD/target/release") --decode d5 --prefix-mem-gib 0 --prefix-ssd-gib 0 \
    < "$PHASE/serve.stdin" 3>&- > "$PHASE/serve.jsonl" 2> "$PHASE/serve.err" &
  SERVE_PID=$!
  echo "$SERVE_PID" > "$PHASE/serve.pid"
  local ready_url=http://127.0.0.1:$PORT/v1
  RUN_DIR=
  for _ in $(seq 1 120); do
    kill -0 "$SERVE_PID" 2>/dev/null || fail "$label exited before ready"
    if [ -f "$PHASE/serve.jsonl" ]; then
      RUN_DIR=$(event_value "$PHASE/serve.jsonl" run_dir event=ready "url=$ready_url" "label=$label" "throttle=$level")
    fi
    if [ -n "$RUN_DIR" ]; then break; fi
    sleep 1
  done
  [ -n "$RUN_DIR" ] || fail "$label failed to become ready"
  URL=${ready_url%/v1}
  [ -d "$RUN_DIR" ] || fail "$label missing launcher run directory"
  printf '%s\n' "$RUN_DIR" > "$PHASE/run-dir.txt"
}

finish() {
  local level=$1
  stop_serve || fail 'Launcher did not stop cleanly'
  cp "$RUN_DIR/status.json" "$PHASE/status.json"
  python3 tools/ab-guard.py --expect "$level" "$PHASE"
  for rank in rank0 rank1; do
    [ -s "$RUN_DIR/$rank/log" ] || fail "Missing log for $rank: $RUN_DIR"
  done
}

run_load() {
  local label=$1 target=$2 mix=${3:-alternating}
  serve "$label" "$target"
  bounded 690 python3 tools/power-load.py --minutes 11 --mix "$mix" --url "$URL" > "$PHASE/load.jsonl"
  finish "$target"
}

run_load power-none none
step 'derive targets from the higher steady mean GPU W across the two Macs'
python3 tools/power-report.py --derive-targets "$S" | tee "$S/targets.tsv"
while read -r pct target; do
  run_load "power-$pct-pct" "$target"
done < "$S/targets.tsv"

mix_target=$(awk '$1 == 70 {print $2}' "$S/targets.tsv")
run_load power-prefill-heavy "$mix_target" prefill-heavy
run_load power-decode-heavy "$mix_target" decode-heavy

probe() {
  local label=$1 target=$2
  serve "$label" "$target"
  bounded 240 python3 tools/power-load.py --probe --url "$URL" > "$PHASE/probe.json"
  finish "$target"
}
probe probe-none none
probe probe-low "$(awk '$1 == 40 {print $2}' "$S/targets.tsv")"
step 'compare exactness (deliberately different fixed targets)'
cmp -s "$S/probe-none/probe.json" "$S/probe-low/probe.json" || fail 'Throttled probe changed tokens or f32 logprob bits'
step 'probe passed'

step 'cooldown (5 min)'
sleep 300
stop_thermal
bounded 30 "$L" status > "$S/status-after.txt" 2>&1
step report
python3 tools/power-report.py "$S" | tee "$S/report.md"
