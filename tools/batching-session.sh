#!/bin/bash
# One two-Mac sweep on host-b. Build the release workspace and the release http_e2e test before taking the lock.
# TB=<absolute path of the prebuilt http_e2e test>; BIN_DIR defaults to <worktree>/target/release.
# Keep the deployed binaries on the caller's PATH; the sweep uses BIN_DIR only until cleanup.
# leoctl acquire --hosts all --timed exclusive --shm attach --timeout 3600 --duration 5400 -- \
#   bash tools/batching-session.sh "$PWD" <host-a SSH alias>
# Short cancellation retry: use --timeout 900 --duration 720 and pass --only cancel before the worktree.
# Timeline baseline: use --duration 1800 and --only timeline.
# A/B comparison: --timeout 900 --duration 1800 and --only compare; BASE_BIN_DIR=<baseline release binaries> is
# arm A (synced first, then repeated if time allows), BIN_DIR arm B (the candidate). Both arms use the same config,
# workloads, prompts, steps, test executable and order; the pre-session install is synced back before release.
# Estimated 17-20 min from earlier sessions' step times (not measured as a whole).
# --only dspark sweeps closed and burst. Optionally set LEO_BATCHING_BATCHED_OVERLAY to a file of
# [serve] assignments for the batched-prefill arm. The optional
# LEO_BATCHING_REFERENCE points at an archived closed-loop client's JSONL for comparison.
# --only prefill uses the pre-feature main build in BASE_BIN_DIR, then alternates candidate off/on twice.
# Use --duration 14400; estimates and the optional row-cap pass are shown by --dry-run.
# Use --dry-run to print the schedule (no lock, network, or build needed).
set -euo pipefail

usage() { echo "usage: $0 [--dry-run] [--only cancel|timeline|compare|dspark|prefill] <worktree> <host-a SSH alias>" >&2; exit 2; }
DRY=0 MODE=full
while (( $# )); do
  case $1 in
    --dry-run) DRY=1; shift ;;
    --only) case ${2:-} in cancel|timeline|compare|dspark|prefill) MODE=$2; shift 2 ;; *) usage ;; esac ;;
    *) break ;;
  esac
done
[[ $# == 2 && $2 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || usage
# shellcheck source=tools/text-only-args.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/text-only-args.sh"
# shellcheck source=tools/session-lease.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/session-lease.sh"
cd -- "$1" || usage
WS=$PWD
[[ -r tools/batching-report.py && -r tools/concurrency-report.py ]] || usage
PORT=${PORT:-18090}
[[ $PORT =~ ^[1-9][0-9]{3,4}$ ]] || usage
(( PORT >= 1024 && PORT <= 65535 )) || usage
REMOTE=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 "$2")
xdg() { case "$1" in (/*) printf '%s' "$1";; (*) printf '%s' "$2";; esac; }
DATA=$(xdg "${XDG_DATA_HOME:-}" "$HOME/.local/share")/leo
STATE=$(xdg "${XDG_STATE_HOME:-}" "$HOME/.local/state")/leo
CONF=${LEO_CONFIG:-$(xdg "${XDG_CONFIG_HOME:-}" "$HOME/.config")/leo/leo.toml}
WORK=$DATA/workloads/workloads.jsonl
NLL=$DATA/workloads/batch-nll.jsonl
MOE_ROUTES=${LEO_MOE_ROUTES:-'<route sets directory>'}
URL=http://127.0.0.1:$PORT
REPORT=tools/batching-report.py
BIN_DIR=${BIN_DIR:-$WS/target/release}
DEPLOY_PATH=$PATH
SWEEP_PATH="$BIN_DIR:$DEPLOY_PATH"
BASE_BIN_DIR=${BASE_BIN_DIR:-}
BATCHED_OVERLAY=${LEO_BATCHING_BATCHED_OVERLAY:-}
REFERENCE=${LEO_BATCHING_REFERENCE:-}
if [[ $MODE == dspark && -n $BATCHED_OVERLAY ]] && (( ! DRY )); then
  [[ -s $BATCHED_OVERLAY ]] || usage
fi
if [[ $MODE == compare || $MODE == dspark || $MODE == prefill ]]; then
  if (( DRY )); then BASE_BIN_DIR=${BASE_BIN_DIR:-'<baseline bin dir>'}; fi
  # Arm A is installed by the first sync; arm B replaces it later in the session.
  SWEEP_PATH="$BASE_BIN_DIR:$DEPLOY_PATH"
fi
DURATION=5400 ACTIVE_BUDGET=5000 LABEL=batching-session
case $MODE in
  cancel) DURATION=720 ACTIVE_BUDGET=400 LABEL=batching-cancel ;;
  timeline) DURATION=1800 ACTIVE_BUDGET=1520 LABEL=batching-timeline ;;
  compare) DURATION=1800 ACTIVE_BUDGET=1520 LABEL=batching-compare ;;
  dspark) DURATION=9000 ACTIVE_BUDGET=8600 LABEL=batching-dspark ;;
  # Minutes estimated: A 20 + gates 75 + four arms 80 + optional arm 20 + syncs/restore 10 = 205.
  # Round 205 + 15% up to four hours, reserving the last 10 min for cleanup and restore.
  prefill) DURATION=14400 ACTIVE_BUDGET=13800 LABEL=batching-prefill ;;
esac
S=$STATE/runs/$(date -u +%Y%m%dT%H%M%SZ)-$LABEL
LAUNCH_PID='' ACTIVE_PID='' MEM_A='' MEM_B='' RESTORE=0 FAILED=0
MEM_STARTED=0
# Leave time for cleanup and the config restore sync before acquire's hard deadline.
DEADLINE=$((SECONDS + ACTIVE_BUDGET))

show() { printf ' %q' "$@"; printf '\n'; }
run() { if (( DRY )); then show "$@"; else "$@"; fi; }
note() {
  if (( DRY )); then printf '\n# %s\n' "$*";
  else printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$S/steps.txt"; fi
}
fail() { note "FAILED: $*" >&2; exit 1; }
result() { if (( ! DRY )); then printf '%s\t%s\n' "$1" "$2" >> "$S/results.tsv"; note "$1 rc=$2"; fi; }
event() {
  jq -Rc --arg e "$2" 'fromjson? | select(type == "object" and .schema == 1 and .event == $e)' "$1" | tail -1
}

# Only touch recorded children. Give the launcher's own TERM and rank shutdown time to finish.
stop_pid() {
  local pid=$1 grace=$2 start=$SECONDS
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    while kill -0 "$pid" 2>/dev/null; do
      if (( SECONDS - start >= grace )); then
        kill -KILL "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        return 1
      fi
      sleep 0.2
    done
  fi
  wait "$pid" 2>/dev/null || true
}

health() {
  (( SECONDS < DEADLINE )) || fail 'session time budget reached'
  if (( MEM_STARTED )); then
    if ! kill -0 "$MEM_A" 2>/dev/null || ! kill -0 "$MEM_B" 2>/dev/null; then
      fail 'memory sampling ended prematurely'
    fi
    python3 "$REPORT" memory-floor "$S" || fail 'memory headroom below 24 GB, or samples missing/stale'
  fi
}

# Run one foreground-equivalent step with a bound. TERM goes to leoctl itself, not a PID selected by pattern.
logged() {
  local key=$1 secs=$2 code=0 start=$SECONDS
  shift 2
  note "$key (bound ${secs}s)"
  if (( DRY )); then printf ' # %s.out (+ .jsonl for launches)\n' "$key"; show "$@"; return; fi
  health
  if [[ "${1:-}" == leoctl && "${2:-}" == run ]]; then
    "$@" > "$S/$key.jsonl" 2> "$S/$key.out" &
  else
    "$@" > "$S/$key.out" 2>&1 &
  fi
  ACTIVE_PID=$!
  while kill -0 "$ACTIVE_PID" 2>/dev/null; do
    health
    if (( SECONDS - start >= secs )); then
      stop_pid "$ACTIVE_PID" 20 || true
      code=124
      break
    fi
    sleep 2
  done
  if (( code == 0 )); then wait "$ACTIVE_PID" || code=$?; fi
  ACTIVE_PID=
  result "$key" "$code"
  return "$code"
}

# shellcheck disable=SC2329 # invoked by the EXIT trap via cleanup
stop_samplers() {
  if [[ -n $MEM_A ]]; then stop_pid "$MEM_A" 3 || true; MEM_A=; fi
  if [[ -n $MEM_B ]]; then stop_pid "$MEM_B" 3 || true; MEM_B=; fi
  MEM_STARTED=0
}
# shellcheck disable=SC2329 # invoked by the EXIT trap
cleanup() {
  local code=$?
  trap - EXIT
  trap '' INT TERM HUP
  export PATH="$DEPLOY_PATH"
  if [[ -n $ACTIVE_PID ]]; then stop_pid "$ACTIVE_PID" 20 || code=1; ACTIVE_PID=; fi
  if [[ -n $LAUNCH_PID ]]; then stop_pid "$LAUNCH_PID" 60 || code=1; LAUNCH_PID=; fi
  stop_samplers
  if (( RESTORE )); then
    # Restore the deployed binaries as well as the config before the cooperative service can relaunch.
    if cp -p "$S/leo.toml.before" "$CONF"; then
      DEADLINE=$((SECONDS + 240))
      logged sync-restore 180 leoctl sync || code=1
    else
      note "restore leo.toml from $S/leo.toml.before before the next launch"
      code=1
    fi
  fi
  if [[ ! -s $S/quiet-after.out ]]; then
    DEADLINE=$((SECONDS + 20))
    if [[ $MODE == compare || $MODE == dspark || $MODE == prefill ]]; then
      # The report checks that the quiet setup after the restore is the one found before the session.
      logged quiet-after 10 leoctl quiet status --json || code=1
    else
      logged quiet-after 10 leoctl quiet status || code=1
    fi
  fi
  if [[ $MODE == cancel || $MODE == timeline ]]; then
    # The full report expects the whole sweep; keep the targeted client's result and logs instead.
    if [[ -r $S/results.tsv ]]; then cat "$S/results.tsv"; fi
  else
    report_session > "$S/summary.md" 2> "$S/report.err" || code=1
    cat "$S/summary.md"
  fi
  note "exit=$code; artifacts: $S"
  exit "$code"
}

report_session() {
  if [[ $MODE == compare ]]; then
    run python3 "$REPORT" compare "$S"
  elif [[ $MODE == dspark ]]; then
    local args=("$S")
    if [[ -n $REFERENCE ]]; then args+=("$REFERENCE"); fi
    run python3 "$REPORT" dspark "${args[@]}"
  elif [[ $MODE == prefill ]]; then
    run python3 "$REPORT" prefill "$S"
  else
    run python3 "$REPORT" "$S"
  fi
}
END_EPOCH=$(( $(date +%s) + DURATION ))
# Never change the quiet setup. The live status must say no throttle now. The configured
# schedule (`[quiet] hours`, `watts`) must also be unset unless a live `off` override lasts past the acquire window;
# --only prefill also accepts a scheduled window whose next quiet boundary is after the acquire window.
# When the status record lacks the config fields, read them from the config instead.
quiet_gate() {
  local quiet configured
  quiet=$(event "$S/$1.out" quiet_status)
  [[ -n $quiet ]] || fail "$1: no quiet status record"
  jq -e '.throttle == "none"' <<< "$quiet" >/dev/null || fail "$1: quiet throttle is active"
  if ! jq -e --argjson end "$END_EPOCH" '.override.live == true and .override.mode == "off"
      and (.override.until == null or .override.until >= $end)' <<< "$quiet" >/dev/null; then
    if [[ $MODE == prefill ]] && jq -e --argjson end "$END_EPOCH" \
        '.in_hours == false and (.until | type == "number") and .until > $end' <<< "$quiet" >/dev/null; then
      return
    fi
    configured=$(jq -c 'select(has("hours") and has("watts")) | {hours, watts}' <<< "$quiet")
    if [[ -z $configured ]]; then
      configured=$(python3 "$REPORT" quiet-config "$CONF") || fail 'unreadable [quiet] config'
    fi
    jq -e '.hours == null and .watts == null' <<< "$configured" >/dev/null \
      || fail "$1: quiet hours are configured and the override ends before the session"
  fi
}
if (( DRY )); then
  TB=${TB:-'<prebuilt http_e2e>'}
  note "check the attach lease (leoctl --json lease verify), quiet window, prebuilt binaries and fixtures; session: $S"
  if [[ $MODE == prefill ]]; then
    note 'estimated 185 min without optional arm, 205 min with it: A 20 + gates 75 + off/on arms 80 + optional 20 + syncs/restore 10'
    note "reserve ${DURATION}s total (4 h, including margin); ${ACTIVE_BUDGET}s active budget, remainder for restore"
  fi
else
  for cmd in jq python3 curl lsof shasum; do command -v "$cmd" >/dev/null || usage; done
  only=
  if [[ $MODE != full ]]; then only="--only $MODE "; fi
  LEASE=$(session_lease leoctl "--timeout 3600 --duration $DURATION -- bash $0 $only$WS $2") || exit 2
  # the multicall layout (leo + alias symlinks), which a sync under a lease needs of every arm
  tools/link-aliases.sh "$BIN_DIR" || exit 2
  if [[ ($MODE == compare || $MODE == dspark || $MODE == prefill) && $BASE_BIN_DIR == /* ]]; then
    tools/link-aliases.sh "$BASE_BIN_DIR" || exit 2
  fi
  for name in leoctl leo-rank leo-shmd; do
    type -P "$name" >/dev/null || { echo "missing deployed $name on the original PATH" >&2; exit 2; }
    [[ -x $BIN_DIR/$name ]] || { echo "missing sweep binary: $BIN_DIR/$name" >&2; exit 2; }
    if [[ $MODE == compare || $MODE == dspark || $MODE == prefill ]]; then
      [[ $BASE_BIN_DIR == /* && -x $BASE_BIN_DIR/$name ]] || { echo "set BASE_BIN_DIR (absolute) to the baseline binaries: missing $name" >&2; exit 2; }
    fi
  done
  lease_build "$BIN_DIR" || exit 2
  if [[ $MODE == compare || $MODE == dspark || $MODE == prefill ]]; then
    lease_build "$BASE_BIN_DIR" || exit 2
    [[ -n ${BASE_BUILD_REV:-} ]] && git rev-parse --verify "${BASE_BUILD_REV}^{commit}" >/dev/null || {
      echo 'set BASE_BUILD_REV to the baseline build commit' >&2; exit 2;
    }
  fi
  if [[ $MODE == dspark ]]; then
    [[ $MOE_ROUTES == /* && -s $MOE_ROUTES/v2x5.bin && -s $MOE_ROUTES/v6x5.bin ]] || {
      echo 'set LEO_MOE_ROUTES to an absolute directory containing v2x5.bin and v6x5.bin on both hosts' >&2; exit 2;
    }
  fi
  [[ ${TB:-} == /* && -x $TB ]] || { echo 'set TB to the absolute path of the prebuilt release http_e2e test' >&2; exit 2; }
  [[ -r $CONF ]] || { echo "missing config: $CONF" >&2; exit 2; }
  if [[ $MODE == full || $MODE == compare || $MODE == dspark ]]; then
    [[ -s $WORK && -s $NLL ]] || { echo "missing workloads: $WORK, $NLL" >&2; exit 2; }
  elif [[ $MODE == timeline || $MODE == prefill ]]; then
    [[ -s $WORK ]] || { echo "missing workloads: $WORK" >&2; exit 2; }
  fi
  mkdir -p "$STATE/runs"
  mkdir -m 700 "$S"
  printf '%s\n' "$LEASE" > "$S/lease.jsonl"
  trap cleanup EXIT
  trap 'exit 1' INT TERM HUP
  git rev-parse HEAD > "$S/git-rev.txt"
  git status --short >> "$S/git-rev.txt"
  if [[ $MODE == compare || $MODE == dspark || $MODE == prefill ]]; then
    for arm in A B; do
      if [[ $arm == A ]]; then dir=$BASE_BIN_DIR; else dir=$BIN_DIR; fi
      for name in leoctl leo-rank leo-shmd; do
        printf '%s\t%s\t%s\n' "$arm" "$name" "$(shasum -a 256 < "$dir/$name" | cut -d' ' -f1)"
      done
    done > "$S/bins.tsv"
    printf 'test\thttp_e2e\t%s\n' "$(shasum -a 256 < "$TB" | cut -d' ' -f1)" >> "$S/bins.tsv"
    {
      printf 'A baseline (declared): '; git rev-parse "${BASE_BUILD_REV}^{commit}"
      printf 'B worktree HEAD (build must match): '; git rev-parse HEAD
      printf '\nBaseline ancestor subjects:\n'; git log --format='%h %s' "$BASE_BUILD_REV"
      printf '\nCandidate ancestor subjects:\n'; git log --format='%h %s' HEAD
    } > "$S/builds.txt"
  fi
fi
note 'prerequisites (offline before the first sync)'

if (( DRY )) && [[ $MODE == compare || $MODE == dspark || $MODE == prefill ]]; then
  note "build provenance: baseline \${BASE_BUILD_REV:?required} and candidate HEAD; record ancestor subjects and binary hashes"
fi
# The first hardware command (after offline config edits) is sync, under our acquire.
run cp -p "$CONF" "$S/leo.toml.before"
RESTORE=1
run python3 tools/concurrency-report.py set-max-sequences "$CONF" 8
run python3 tools/concurrency-report.py set-http-port "$CONF" "$PORT"
# Pre-feature baselines do not parse the new keys. All candidate phases set their policy explicitly.
# For compare/dspark with a later baseline, use `prefill_batch_from = 9` on both builds, including the repeat, to
# keep prefill batching off. The baseline setting is `INITIAL_PREFILL`.
INITIAL_PREFILL=9
if [[ $MODE == compare || $MODE == dspark || $MODE == prefill ]]; then INITIAL_PREFILL=default; fi
# Controlled sweeps set the DSpark threshold also for a baseline whose default differs.
INITIAL_DSPARK=default
if [[ $MODE == prefill || ( $MODE == dspark && -n $BATCHED_OVERLAY ) ]]; then INITIAL_DSPARK=2; fi
run python3 "$REPORT" serve-keys "$CONF" "$INITIAL_DSPARK" "$INITIAL_PREFILL"
run export PATH="$SWEEP_PATH"
if [[ $MODE == dspark ]]; then
  result arrival-sweep 0
  if [[ -n $BATCHED_OVERLAY ]]; then result batched-prefill-arm 0; fi
fi
logged sync-batched 300 leoctl sync || fail 'initial sync'
logged quiet-before 10 leoctl quiet status --json || fail 'quiet status'
if (( ! DRY )); then quiet_gate quiet-before; fi
note 'check both HTTP listeners'
if (( DRY )); then
  show lsof -nP "-iTCP:$PORT" -sTCP:LISTEN
  show "${REMOTE[@]}" "if lsof -nP -iTCP:$PORT -sTCP:LISTEN; then exit 1; fi"
else
  if lsof -nP "-iTCP:$PORT" -sTCP:LISTEN > "$S/port-local.out" 2>&1; then fail "port $PORT is occupied"; fi
  logged port-remote 20 "${REMOTE[@]}" "if lsof -nP -iTCP:$PORT -sTCP:LISTEN; then exit 1; fi" || fail 'remote port check'
fi
if [[ $MODE == full || $MODE == timeline || $MODE == prefill || $MODE == compare || $MODE == dspark ]]; then
  note 'verify both hosts have the same workload files'
  FIXTURES=(workloads)
  if [[ $MODE == full || $MODE == compare || $MODE == dspark ]]; then FIXTURES+=(batch-nll); fi
  for name in "${FIXTURES[@]}"; do
    fixture=$DATA/workloads/$name.jsonl
    cmd=$(printf 'shasum -a 256 -- %q' "$fixture")
    logged "sha-local-$name" 20 shasum -a 256 -- "$fixture" || fail "unreadable on host-b: $fixture"
    logged "sha-remote-$name" 20 "${REMOTE[@]}" "$cmd" || fail "unreadable on host-a: $fixture"
    if (( ! DRY )); then
      cmp -s "$S/sha-local-$name.out" "$S/sha-remote-$name.out" || fail "fixture differs across hosts: $fixture"
    fi
  done
fi
if [[ $MODE == dspark ]]; then
  note 'verify both hosts have identical MoE route sets'
  for name in v2x5 v6x5; do
    fixture=$MOE_ROUTES/$name.bin
    cmd=$(printf 'shasum -a 256 -- %q' "$fixture")
    logged "sha-local-$name" 20 shasum -a 256 -- "$fixture" || fail "unreadable route set: $fixture"
    logged "sha-remote-$name" 20 "${REMOTE[@]}" "$cmd" || fail "unreadable remote route set: $fixture"
    if (( ! DRY )); then
      cmp -s "$S/sha-local-$name.out" "$S/sha-remote-$name.out" || fail "route set differs across hosts: $fixture"
    fi
  done
fi

note 'monitor memory on both hosts (stop below 24 GB)'
if (( DRY )); then
  show python3 tools/mem-sample.py --interval 2 --duration "$DURATION"
  show "${REMOTE[@]}" "python3 - --interval 2 --duration $DURATION" '< tools/mem-sample.py'
else
  python3 tools/mem-sample.py --interval 2 --duration "$DURATION" > "$S/mem-b.jsonl" 2> "$S/mem-b.err" & MEM_B=$!
  "${REMOTE[@]}" "python3 - --interval 2 --duration $DURATION" < tools/mem-sample.py > "$S/mem-a.jsonl" 2> "$S/mem-a.err" & MEM_A=$!
  for _ in {1..30}; do
    [[ -s $S/mem-a.jsonl && -s $S/mem-b.jsonl ]] && break
    sleep 1
  done
  MEM_STARTED=1
  health
fi

run_dir() {
  local dir
  dir=$(event "$S/$1.jsonl" "$2" | jq -r '.run_dir // empty')
  [[ -n $dir && -d $dir ]] || return 1
  printf '%s\t%s\n' "$1" "$dir" >> "$S/runs.tsv"
  printf '%s\n' "$dir"
}

bench() {
  local name=$1 limit=$2
  shift 2
  logged "$name" "$limit" leoctl run --json --label "$name" -- "$@" || return 1
  if (( ! DRY )); then LAST_DIR=$(run_dir "$name" exited) || fail "no run dir for $name"; fi
}
LAST_DIR='<run dir>'
BENCH='' BENCH_WORK='' PLAIN=()
if [[ $MODE == cancel || $MODE == full ]]; then
  # Plain references (EOS-biased, `leo`) for the batched plain launch; the full session also compares workload answers.
  PLAIN_ARGS=(--configs plain --identity --regression-prompts --identity-config plain --warmup 0 --reps 0)
  if [[ $MODE == full ]]; then
    PLAIN_ARGS+=(--prompts-jsonl "$WORK" --prompts-limit 3 --prompts-tokens 512 --prompts-configs plain)
  fi
  bench batch-plain 420 bench "${PLAIN_ARGS[@]}" || fail 'plain references'
  PLAIN=(LEO_E2E_CONFIG=leo LEO_E2E_BENCH="$LAST_DIR" LEO_E2E_BENCH_WORK="$LAST_DIR")
fi
if [[ $MODE == full ]]; then
  bench batch-d5-128 420 bench --configs d5 --identity --regression-prompts --identity-config d5 --warmup 1 --reps 5 --prompt-tokens 128 --tokens 256 || fail 'identity bench'
  BENCH=$LAST_DIR
  bench batch-d5-work 700 bench --configs d5 --reps 0 --prompts-jsonl "$WORK" --prompts-limit 12 --prompts-tokens 512 --prompts-configs d5 || fail 'workload bench'
  BENCH_WORK=$LAST_DIR
  bench batch-regression 420 regression || FAILED=1
  # Code is stored as the two separate HumanEval and MBPP sets in workloads.jsonl.
  bench batch-probe 420 probe batch --prompts-jsonl "$WORK" --prompts-sets humaneval,mbpp,gsm8k --batch 1,2,3,4,6,8 || FAILED=1
  for b in 8 4; do
    bench "batch-nll-$b" 480 bench --reps 0 --nll-jsonl "$NLL" --nll-batch "$b" --nll-tokens 256 || FAILED=1
  done
fi

wait_serve_memory() {
  if (( DRY )); then
    note 'wait up to 120 s for both hosts to have at least 48 GB available'
    show python3 "$REPORT" memory-ready "$S"
    return
  fi
  local start=$SECONDS
  until python3 "$REPORT" memory-ready "$S"; do
    health
    (( SECONDS - start < 120 )) || fail 'both hosts did not regain 48 GB of available memory'
    sleep 2
  done
}
serve() {
  local phase=$1 start=$SECONDS ready=
  shift
  if [[ $MODE == prefill ]]; then
    wait_serve_memory
    start=$SECONDS
  fi
  note "serve-$phase"
  # Text-only on builds that serve images by default; an older arm's build is text-only already.
  local text_only
  text_only=$(text_only_args)
  if (( DRY )); then show leoctl serve --json --label "batch-$phase" -- $text_only "$@"; LAUNCH_PID='<serve pid>'; return; fi
  health
  leoctl serve --json --label "batch-$phase" -- $text_only "$@" > "$S/serve-$phase.jsonl" 2> "$S/serve-$phase.out" & LAUNCH_PID=$!
  printf '%s\n' "$LAUNCH_PID" > "$S/serve-$phase.pid"
  while kill -0 "$LAUNCH_PID" 2>/dev/null && (( SECONDS - start < 120 )); do
    health
    ready=$(event "$S/serve-$phase.jsonl" ready)
    [[ -z $ready ]] || break
    sleep 1
  done
  if [[ -z $ready ]] || ! curl -fsS -m 5 "$URL/v1/models" > "$S/serve-$phase-models.json"; then
    fail "serve-$phase not ready"
  fi
}
finish_serve() {
  local phase=$1 start=$SECONDS
  note "finish-$phase"
  if [[ $MODE == timeline || $MODE == prefill || $MODE == compare || ( $MODE == dspark && $phase != shipped ) ]]; then
    run kill -USR1 "$LAUNCH_PID" || fail "serve-$phase exited before drain"
  fi
  if (( DRY )); then
    if [[ $MODE == timeline || $MODE == prefill || $MODE == compare || $MODE == dspark || ($phase == default && $MODE == full) ]]; then
      note 'wait for natural drain exit (bound 60s)'
    else
      show kill -TERM "$LAUNCH_PID"
    fi
    return
  fi
  if [[ $MODE == timeline || $MODE == prefill || $MODE == compare || $MODE == dspark || ($phase == default && $MODE == full) ]]; then
    while kill -0 "$LAUNCH_PID" 2>/dev/null && (( SECONDS - start < 60 )); do health; sleep 2; done
    if kill -0 "$LAUNCH_PID" 2>/dev/null; then fail 'launcher did not exit after drain'; fi
    wait "$LAUNCH_PID" || FAILED=1
  else
    kill -0 "$LAUNCH_PID" 2>/dev/null || fail "serve-$phase exited early"
    stop_pid "$LAUNCH_PID" 60 || fail "serve-$phase exceeded the shutdown bound"
  fi
  LAUNCH_PID=
  run_dir "serve-$phase" ready > /dev/null || fail "serve-$phase run dir missing"
}
client_command() {
  local phase=$1 test=$2 secs=$3
  shift 3
  logged "$phase-$test" "$secs" env LEO_E2E_URL="$URL" LEO_E2E_CONFIG=leo@d5 \
    LEO_E2E_BENCH="$BENCH" LEO_E2E_BENCH_WORK="$BENCH_WORK" LEO_E2E_WORKLOADS="$WORK" \
    LEO_E2E_ARRIVALS=closed \
    LEO_E2E_OUT="$S/client-$phase.jsonl" LEO_E2E_SAMPLED="$S/sampled" LEO_E2E_THINK_TOKENS=1024 "$@" \
    "$TB" --ignored --exact "$test" --nocapture --test-threads=1
}
client() {
  client_command "$@" || FAILED=1
}
OFF=(--prefix-mem-gib 0 --prefix-ssd-gib 0)
if [[ $MODE == dspark || $MODE == prefill ]]; then
  warm_speed() {
    local phase=$1 streams=${2:-6}
    client_command "$phase-warm" concurrent_speed 240 LEO_E2E_SPEED_STREAMS="$streams" LEO_E2E_SPEED_SETS=code \
      LEO_E2E_CONCURRENT_MAX_TOKENS=96 "${@:3}" || fail "$phase served warm-up"
  }
  sweep_arrivals() {
    local phase=$1 arrivals=$2
    client_command "$phase-$arrivals" concurrent_speed 1400 LEO_E2E_ARRIVALS="$arrivals" \
      LEO_E2E_SPEED_STREAMS=2,4,6,8 LEO_E2E_SPEED_SETS=code,gsm8k,thinking LEO_E2E_CONCURRENT_MAX_TOKENS= \
      || fail "$phase $arrivals sweep"
  }
fi
if [[ $MODE == prefill ]]; then
  prefill_sweeps() {
    local phase=$1
    LEO_TIMELINE=0 serve "$phase" "${OFF[@]}"
    warm_speed "$phase"
    if [[ $phase == on-1 ]]; then
      client_command "$phase" served_equals_bench 420 || fail 'B=1 served vs bench with batching enabled'
    fi
    sweep_arrivals "$phase" closed
    sweep_arrivals "$phase" burst
    finish_serve "$phase"
  }

  note 'pre-feature baseline: d5 identity references, then both arrival regimes'
  bench A-bench 420 bench --configs d5 --identity --regression-prompts --identity-config d5 --warmup 0 --reps 0 || fail 'baseline bench'
  prefill_sweeps A

  run export PATH="$BIN_DIR:$DEPLOY_PATH"
  run python3 "$REPORT" serve-keys "$CONF" 2 9 4096
  logged sync-B 300 leoctl sync || fail 'candidate sync'
  logged quiet-B 10 leoctl quiet status --json || fail 'candidate quiet status'
  if (( ! DRY )); then quiet_gate quiet-B; fi
  LEO_TIMELINE=0 serve B-warmup "${OFF[@]}"
  warm_speed B
  finish_serve B-warmup

  note 'candidate gates: regression, identity/regression prompts, paired prefill NLL'
  bench B-regression 600 regression || fail 'regression'
  bench B-bench 420 bench --configs d5 --identity --regression-prompts --identity-config d5 --warmup 0 --reps 0 || fail 'candidate bench'
  BENCH=$LAST_DIR
  for mix in 8,24 8,16 31,31 0; do
    batch=2
    if [[ $mix == 0 ]]; then batch=4; fi
    bench "prefill-nll-${mix//,/-}" 900 bench --reps 0 --nll-jsonl "$WORK" --nll-sets humaneval,mbpp \
      --nll-tokens 128 --nll-prefill-batch "$batch" --nll-prefill-batch-cut "$mix" || fail "prefill NLL $mix"
  done
  for mix in 8,24 8,16; do
    bench "prefill-nll-gsm8k-${mix//,/-}" 1500 bench --reps 0 --nll-jsonl "$WORK" --nll-sets gsm8k \
      --nll-tokens 128 --nll-prefill-batch 2 --nll-prefill-batch-cut "$mix" || fail "prefill NLL gsm8k $mix"
  done
  # Preserve the bucket results without treating ΔNLL as a session-stopping gate.
  logged prefill-gates 60 python3 "$REPORT" prefill-gates "$S" || fail 'prefill rank/control/reference gates'
  run cat "$S/prefill-gates.out"
  timings=(probe prefill --parts batch --batch-mix 72,72 --batch-mix 72,72,72,72
           --batch-mix 72,72,72,72,72,72 --batch-mix 72,72,72,72,72,72,72,72)
  bench B-prefill-probe 420 "${timings[@]}" || fail 'prefill timing probe'

  for phase in off-1 on-1 off-2 on-2 on-rows-1024; do
    from=9 rows=4096
    if [[ $phase == on-* ]]; then from=2; fi
    if [[ $phase == on-rows-1024 ]]; then
      if (( ! DRY && DEADLINE - SECONDS < 1800 )); then
        note "skip optional 1024-row arm: $((DEADLINE - SECONDS)) s left in active budget"
        break
      fi
      note 'optional 1024-row arm (only if at least 30 min remain after the four required arms)'
      rows=1024
    fi
    run python3 "$REPORT" serve-keys "$CONF" 2 "$from" "$rows"
    logged "sync-$phase" 180 leoctl sync || fail "$phase config sync"
    prefill_sweeps "$phase"
    if [[ $phase == on-1 ]]; then
      LEO_TIMELINE=1 serve on-1-trace "${OFF[@]}"
      client_command on-1-trace concurrent_speed 240 LEO_E2E_ARRIVALS=burst \
        LEO_E2E_SPEED_STREAMS=6 LEO_E2E_SPEED_SETS=code LEO_E2E_CONCURRENT_MAX_TOKENS=96 || fail 'trace cell'
      finish_serve on-1-trace
    fi
  done
  if (( DRY )); then
    note 'cleanup: stop recorded samplers, restore the deployed PATH and config, sync, record quiet status and report'
    show export PATH="$DEPLOY_PATH"
    show cp -p "$S/leo.toml.before" "$CONF"
    show leoctl sync
    show leoctl quiet status --json
    report_session
  fi
  exit "$FAILED"
fi
if [[ $MODE == dspark ]]; then
  # A/B/A uses the same client and prompts; each phase sets its regime explicitly (batched plain by `--decode plain`).
  note 'baseline A1: identity references and B=1 serving'
  bench A1-bench 420 bench --configs d5 --identity --regression-prompts --identity-config d5 --warmup 0 --reps 0 || fail 'baseline bench'
  BASE_BENCH=$LAST_DIR
  serve A1 "${OFF[@]}"
  if [[ -n $BATCHED_OVERLAY ]]; then warm_speed A1; else warm_speed A1 1; fi
  client A1 concurrent_speed 420 LEO_E2E_BENCH="$BASE_BENCH" LEO_E2E_SPEED_STREAMS=1 LEO_E2E_SPEED_SETS=code
  if [[ -n $BATCHED_OVERLAY ]]; then
    sweep_arrivals A1 closed
    sweep_arrivals A1 burst
  fi
  finish_serve A1

  run export PATH="$BIN_DIR:$DEPLOY_PATH"
  run python3 "$REPORT" serve-keys "$CONF" "$INITIAL_DSPARK"
  logged sync-B 300 leoctl sync || fail 'candidate sync'
  logged quiet-B 10 leoctl quiet status --json || fail 'candidate quiet status'
  if (( ! DRY )); then quiet_gate quiet-B; fi
  serve B-warmup "${OFF[@]}"
  warm_speed B
  finish_serve B-warmup
  bench B-regression 600 regression || FAILED=1
  bench B-bench 420 bench --configs d5 --identity --regression-prompts --identity-config d5 --warmup 0 --reps 0 || fail 'candidate bench'
  BENCH=$LAST_DIR
  bench B-work 700 bench --configs d5 --reps 0 --prompts-jsonl "$WORK" --prompts-limit 12 --prompts-tokens 512 --prompts-configs d5 || fail 'workload references'
  BENCH_WORK=$LAST_DIR
  for b in 8 4; do
    bench "B-nll-$b" 480 bench --reps 0 --nll-jsonl "$NLL" --nll-batch "$b" --nll-tokens 256 || FAILED=1
  done
  bench B-nll-ragged 600 bench --reps 0 --nll-jsonl "$NLL" --nll-batch 6 --nll-verify-rows 6,5,5,4,3,2 --nll-tokens 256 || FAILED=1
  bench B-nll-uniform 600 bench --reps 0 --nll-jsonl "$NLL" --nll-batch 6 --nll-verify-rows 5 --nll-tokens 256 || FAILED=1
  bench B-probe-batch 420 probe batch --prompts-jsonl "$WORK" --prompts-sets humaneval,mbpp,gsm8k --batch 1,2,3,4,6,8 || FAILED=1
  bench B-probe-verify 900 probe verify-batch --streams 2,6 --rows 5 --mix 6,5,5,4,3,2 --ctx 2048 --collective tp,identity --check --part all,trunk,head,core,window,attn,index || FAILED=1
  bench B-probe-draft 600 probe draft --streams 2,6 --depths 5 --ctx 2048 --collective tp,identity || FAILED=1
  bench B-probe-stages 600 probe stages --rows 10,30 --collective tp,identity --no-grouped-moe || FAILED=1
  bench B-probe-moe 600 probe moe --routes "$MOE_ROUTES" --sets v2x5,v6x5 || FAILED=1

  for phase in spec plain sliced repeat trace shipped; do
    case $phase in
      sliced) ds=9 ;;
      shipped) ds=default ;;
      *) ds=2 ;;
    esac
    run python3 "$REPORT" serve-keys "$CONF" "$ds"
    logged "sync-$phase" 180 leoctl sync || fail "$phase config sync"
    if [[ $phase == trace ]]; then
      # Do not fill the timeline with warm-up requests.
      serve trace-warmup "${OFF[@]}"
      warm_speed "$phase"
      finish_serve trace-warmup
      LEO_TIMELINE=1 serve "$phase" "${OFF[@]}"
    elif [[ $phase == shipped ]]; then
      serve "$phase" --drain-grace 3
    elif [[ $phase == plain ]]; then
      serve "$phase" "${OFF[@]}" --decode plain
    else
      serve "$phase" "${OFF[@]}"
    fi
    if [[ $phase == plain ]]; then warm_speed "$phase" 6 LEO_E2E_CONFIG=leo
    elif [[ $phase != trace ]]; then warm_speed "$phase"; fi
    case $phase in
      spec)
        client "$phase" served_equals_bench 420
        client "$phase" sampled_request 90
        client "$phase" concurrent_speed 1400 LEO_E2E_SPEED_STREAMS=1,2,3,4,6,8 LEO_E2E_SPEED_SETS=code,gsm8k,thinking \
          LEO_E2E_CONCURRENT_MAX_TOKENS=
        sweep_arrivals "$phase" burst
        client "$phase" concurrent_equals_bench 300 LEO_E2E_EXACT=0 LEO_E2E_STREAMS=8
        client "$phase" staggered_join 180
        client "$phase" cancel_under_load 180 LEO_E2E_EXACT=0 ;;
      plain) client "$phase" concurrent_speed 1200 LEO_E2E_CONFIG=leo LEO_E2E_SPEED_STREAMS=2,3,4,6,8 LEO_E2E_SPEED_SETS=code,gsm8k,thinking ;;
      sliced)
        client "$phase" concurrent_speed 1500 LEO_E2E_SPEED_STREAMS=2,3,4,6,8 LEO_E2E_SPEED_SETS=code,gsm8k,thinking
        client "$phase" concurrent_equals_bench 300 LEO_E2E_EXACT=1 LEO_E2E_STREAMS=4 ;;
      repeat) client "$phase" concurrent_speed 900 LEO_E2E_SPEED_STREAMS=2,4,6 LEO_E2E_SPEED_SETS=code,gsm8k,thinking ;;
      trace) client "$phase" concurrent_speed 300 LEO_E2E_CONCURRENT_MAX_TOKENS=96 LEO_E2E_SPEED_STREAMS=2,6 LEO_E2E_SPEED_SETS=code ;;
      shipped)
        client "$phase" concurrent_speed 420 LEO_E2E_SPEED_STREAMS=2,4,6 LEO_E2E_SPEED_SETS=mix
        client "$phase" staggered_join 180
        client "$phase" preempt_under_load 180 LEO_E2E_DRAIN_PID="$LAUNCH_PID" LEO_E2E_DRAIN_GRACE_S=3 LEO_E2E_EXACT=0 ;;
    esac
    finish_serve "$phase"
    if [[ $phase == spec && -n $BATCHED_OVERLAY ]]; then
      run cp -p "$CONF" "$S/leo.toml.spec"
      run cp -p "$BATCHED_OVERLAY" "$S/batched-prefill.serve"
      run python3 "$REPORT" serve-overlay "$CONF" "$S/batched-prefill.serve" || fail 'batched-prefill config overlay'
      logged sync-batched-prefill 180 leoctl sync || fail 'batched-prefill config sync'
      serve batched-prefill "${OFF[@]}"
      warm_speed batched-prefill
      sweep_arrivals batched-prefill closed
      sweep_arrivals batched-prefill burst
      finish_serve batched-prefill
      run cp -p "$S/leo.toml.spec" "$CONF"
    fi
  done
  run export PATH="$BASE_BIN_DIR:$DEPLOY_PATH"
  run python3 "$REPORT" serve-keys "$CONF" "$INITIAL_DSPARK" "$INITIAL_PREFILL"
  logged sync-A2 300 leoctl sync || fail 'baseline repeat sync'
  logged quiet-A2 10 leoctl quiet status --json || fail 'baseline repeat quiet status'
  if (( ! DRY )); then quiet_gate quiet-A2; fi
  bench A2-bench 420 bench --configs d5 --identity --regression-prompts --identity-config d5 --warmup 0 --reps 0 || fail 'baseline repeat bench'
  serve A2 "${OFF[@]}"
  warm_speed A2 1
  client A2 concurrent_speed 420 LEO_E2E_BENCH="$BASE_BENCH" LEO_E2E_SPEED_STREAMS=1 LEO_E2E_SPEED_SETS=code
  finish_serve A2
  if (( DRY )); then
    note 'cleanup: restore deployed binaries and configuration, sync, record quiet status and generate report'
    show cp -p "$S/leo.toml.before" "$CONF"
    show leoctl sync
    show leoctl quiet status --json
    report_session
  fi
  exit "$FAILED"
fi
if [[ $MODE == compare ]]; then
  # Each arm starts from the shipped max_sequences=4 config; the session raises it to 8.
  # Plain decode, same code prompts, steps, client test executable and order. A then B; candidate-only exactness gates; A again if time allows.
  PROBE=(probe batch --prompts-jsonl "$WORK" --prompts-sets humaneval,mbpp --steps 48 --warmup 4)
  SHORT=(LEO_E2E_CONFIG=leo LEO_E2E_CONCURRENT_MAX_TOKENS=48 LEO_E2E_SPEED_STREAMS=4,6 LEO_E2E_SPEED_SETS=code)
  install_arm() {
    local threshold=$INITIAL_PREFILL
    if [[ $1 == B ]]; then threshold=9; fi
    note "install arm $1 from $2 on both hosts"
    run export PATH="$2:$DEPLOY_PATH"
    run python3 "$REPORT" serve-keys "$CONF" "$INITIAL_DSPARK" "$threshold"
    logged "sync-$1" 300 leoctl sync || fail "arm $1 sync"
    logged "quiet-$1" 10 leoctl quiet status --json || fail 'quiet status'
    if (( ! DRY )); then quiet_gate "quiet-$1"; fi
  }
  # $1: arm; $2: 1 for a full arm, 0 for the repeat (untraced probe matrix and long/short serving only).
  arm() {
    local ref=''
    if (( $2 )); then
      # Plain references (EOS-biased, `leo`): the served B=1 answers must be their prefixes, bit for bit.
      bench "$1-bench-plain" 300 bench --configs plain --identity --regression-prompts --warmup 0 --reps 0 || fail "arm $1 plain references"
      ref=$LAST_DIR
    fi
    LEO_TIMELINE=0 bench "$1-probe" 240 "${PROBE[@]}" --batch 1,2,4,6,8 || fail "arm $1 probe"
    if (( $2 )); then
      note 'enable native and Rust trace capture on both ranks for a narrow B=4 probe'
      LEO_TIMELINE=1 bench "$1-probe-trace" 180 "${PROBE[@]}" --batch 4 --collective tp,identity || fail "arm $1 traced probe"
      LEO_TIMELINE=0 bench "$1-stages" 120 probe stages --rows 4 --reps 10 --ctx 2048 --stage-set all --no-grouped-moe || FAILED=1
    fi
    LEO_TIMELINE=0 serve "$1-plain" "${OFF[@]}" --decode plain
    if (( $2 )); then client "$1-identity" served_equals_bench 420 LEO_E2E_CONFIG=leo LEO_E2E_BENCH="$ref"; fi
    client "$1-long" concurrent_speed 360 LEO_E2E_CONFIG=leo LEO_E2E_SPEED_STREAMS=1,2,4,6,8 LEO_E2E_SPEED_SETS=code
    client "$1-short" concurrent_speed 180 "${SHORT[@]}"
    finish_serve "$1-plain"
    if (( $2 )); then
      # Prefill slices next to decode ticks under the row cap, at the widths the policy changes would touch.
      note 'enable native and Rust trace capture on both ranks for a short B=4,6 serve'
      LEO_TIMELINE=1 serve "$1-trace" "${OFF[@]}" --decode plain
      client "$1-trace" concurrent_speed 180 "${SHORT[@]}"
      finish_serve "$1-trace"
    fi
  }
  arm A 1
  install_arm B "$BIN_DIR"
  arm B 1
  note 'candidate exactness gates'
  bench B-regression 420 regression || FAILED=1
  for b in 8 4; do
    bench "B-nll-$b" 480 bench --reps 0 --nll-jsonl "$NLL" --nll-batch "$b" --nll-tokens 256 || FAILED=1
  done
  # The repeat bounds drift and noise within this bracket; skip it rather than run into the restore.
  if (( DRY || DEADLINE - SECONDS > 420 )); then
    install_arm A2 "$BASE_BIN_DIR"
    arm A2 0
  else
    note "skip the A repeat: $((DEADLINE - SECONDS)) s left"
  fi
  if (( DRY )); then
    note 'cleanup: stop recorded samplers, restore the deployed PATH and config, sync, and check the quiet setup'
    show export PATH="$DEPLOY_PATH"
    show cp -p "$S/leo.toml.before" "$CONF"
    show leoctl sync
    show leoctl quiet status --json
    report_session
  fi
  exit "$FAILED"
fi
if [[ $MODE == timeline ]]; then
  # Keep traced and untraced TP at the same prompts, launch limits, and step count.
  PROBE=(probe batch --prompts-jsonl "$WORK" --prompts-sets humaneval,mbpp --batch 1,4 --steps 48 --warmup 4)
  LEO_TIMELINE=0 bench timeline-probe-off 150 "${PROBE[@]}" || fail 'untraced probe'
  note 'enable native and Rust trace capture on both ranks for the next probe'
  LEO_TIMELINE=1 bench timeline-probe 180 "${PROBE[@]}" --collective tp,identity || fail 'traced probe'
  LEO_TIMELINE=0 bench timeline-probe-repeat 150 "${PROBE[@]}" || fail 'untraced probe repeat'
  # `stages` times isolated row-shaped kernels.
  LEO_TIMELINE=0 bench timeline-stages 120 probe stages --rows 1,4 --reps 10 --ctx 2048 --stage-set all --no-grouped-moe || FAILED=1
  LEO_TIMELINE=0 bench timeline-stream 90 probe stream --sizes-gb 4,8 --weight-layers 0 --reps 10 || FAILED=1
  LEO_TIMELINE=0 bench timeline-link 90 jaccl-bench --reps 30 --with-tp || FAILED=1

  for trace in off on; do
    TRACE=0; if [[ $trace == on ]]; then TRACE=1; fi
    note "serving plain with trace $trace"
    LEO_TIMELINE=$TRACE serve "timeline-plain-$trace" "${OFF[@]}" --decode plain
    client "timeline-plain-$trace" concurrent_speed 180 LEO_E2E_CONFIG=leo LEO_E2E_CONCURRENT_MAX_TOKENS=48 \
      LEO_E2E_SPEED_STREAMS=4,6 LEO_E2E_SPEED_SETS=code
    if [[ $trace == off ]]; then
      # Keep one full-length client run to compare with the regular serving benchmark.
      client timeline-plain-long concurrent_speed 240 LEO_E2E_CONFIG=leo \
        LEO_E2E_SPEED_STREAMS=4 LEO_E2E_SPEED_SETS=code
    fi
    finish_serve "timeline-plain-$trace"
  done
  # Record the shipped policy separately; don't compare it to plain probe throughput.
  LEO_TIMELINE=1 serve timeline-default "${OFF[@]}"
  client timeline-default concurrent_speed 180 LEO_E2E_CONCURRENT_MAX_TOKENS=48 LEO_E2E_SPEED_STREAMS=4,6 LEO_E2E_SPEED_SETS=code
  finish_serve timeline-default
  if (( DRY )); then
    note 'cleanup: stop samplers, restore the original config and PATH, and sync'
    show cp -p "$S/leo.toml.before" "$CONF"
    show export PATH="$DEPLOY_PATH"
    show leoctl sync
  fi
  exit "$FAILED"
fi
# Plain requests batch from two on, so this launch measures batched plain steps.
serve batched "${OFF[@]}" --decode plain
client batched served_equals_bench 420 "${PLAIN[@]}"
if [[ $MODE == full ]]; then
  client batched sampled_request 45 "${PLAIN[@]}"
  client batched concurrent_speed 1000 "${PLAIN[@]}" LEO_E2E_SPEED_STREAMS=1,2,3,4,6,8 LEO_E2E_SPEED_SETS=code,gsm8k,thinking
  client batched concurrent_equals_bench 300 "${PLAIN[@]}" LEO_E2E_EXACT=0 LEO_E2E_STREAMS=8
fi
client batched cancel_under_load 120 "${PLAIN[@]}" LEO_E2E_EXACT=0
finish_serve batched

if [[ $MODE == full ]]; then
  run python3 "$REPORT" serve-keys "$CONF" 9
  logged sync-sliced 180 leoctl sync || fail 'sliced config sync'
  serve sliced "${OFF[@]}"
  # concurrent_equals_bench compares the sampled request with this answer served alone.
  client sliced sampled_request 45
  client sliced concurrent_speed 800 LEO_E2E_SPEED_STREAMS=2,3,4 LEO_E2E_SPEED_SETS=code,gsm8k,thinking
  client sliced concurrent_equals_bench 300 LEO_E2E_EXACT=1 LEO_E2E_STREAMS=4
  finish_serve sliced

  # The shipped dspark_batch_from.
  run python3 "$REPORT" serve-keys "$CONF" default
  logged sync-default 180 leoctl sync || fail 'default config sync'
  serve default --drain-grace 3
  client default concurrent_speed 420 LEO_E2E_SPEED_STREAMS=2,4,6 LEO_E2E_SPEED_SETS=mix
  client default preempt_under_load 180 LEO_E2E_DRAIN_PID="$LAUNCH_PID" LEO_E2E_DRAIN_GRACE_S=3 LEO_E2E_EXACT=0
  finish_serve default
fi

if (( DRY )); then
  note 'cleanup: stop recorded samplers, restore the deployed PATH and config, sync, and log quiet status'
  show export PATH="$DEPLOY_PATH"
  show cp -p "$S/leo.toml.before" "$CONF"
  show leoctl sync
  show leoctl quiet status
  if [[ $MODE == cancel ]]; then show cat "$S/results.tsv"; else report_session; fi
fi
exit "$FAILED"
