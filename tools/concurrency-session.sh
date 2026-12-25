#!/bin/bash
# Several requests in flight: ONE `leoctl acquire` session on the lock host, from the leo worktree (about 30-45 min
# [est.]; 6-8 min less when this build's bench references are already recorded), with a segment resident and no
# cooperative `leoctl serve` alive (stop it first: its front holds 127.0.0.1:18080 even while preempted).
# Before the session (on the lock host, in the worktree):
#   CARGO_BUILD_JOBS=6 cargo build --release --workspace && tools/check.sh
#   cargo test --release -p leo-rank --test http_e2e --no-run      # the client (the lookup below finds it)
# Then:
#   leoctl acquire --hosts all --timed exclusive --shm attach --timeout 3600 --duration 3600 -- \
#     bash tools/concurrency-session.sh "$PWD" <ssh alias of the other host>
#   bash tools/concurrency-session.sh --dry-run <worktree> <alias>   # prints every command, runs nothing
# TB=<http_e2e test binary> skips the cargo lookup. MAX_SEQ (default 6) is the session's `[serve] max_sequences`;
# GRACE (default 3) the drain launch's --drain-grace.
#
# Steps (each logs `== <step> <UTC>` and `rc=<code>` to $S/steps.txt; a failing client step does not stop the rest):
#  1. prerequisites: the lease, the client binary, the workload prompts, the session's HTTP port free;
#  2. config: leo.toml gets `[serve] max_sequences = MAX_SEQ`, with `dspark_batch_from` and `prefill_batch_from`
#     set to MAX_SEQ + 1 to keep d5 time-sliced with solo prefills (backed up to $S/leo.toml.before, restored and
#     synced at exit);
#  3. tools/clickhouse-apply.sh (the requests table's `concurrency` column, before the new binaries write rows);
#  4. sync (this worktree's target/release first on PATH); install.txt, git rev, df, the wired collector on both Macs;
#  5. tools/mem-sample.py on both Macs, every 2 s, until the report;
#  6. bench references of this build (reused when recorded for the same build id, the synced leo's sha256, in
#     <state>/runs/concurrency-refs/<sha>/): d5 identity + regression prompts + timed 128, d5 timed 2K, d5 workload (12 per set),
#     plain identity + regression prompts + timed 128, plain workload (3 per set);
#  7. serve d5 with the prefix cache off (cold timings): served_equals_bench, sampled_request,
#     concurrent_equals_bench at 4 and MAX_SEQ streams, concurrent_prefix_hits (records the cold answers),
#     http_speed (128, 2K, 16K and 128K alone), concurrent_speed, cancel_under_load; stop;
#  8. serve plain (cache off): sampled_request, http_speed (128 only), then stop. Concurrent plain requests always
#     batch; use batching-session.sh to report rounding instead of legacy exact comparisons.
#  9. serve d5 with the prefix cache on and --drain-grace GRACE: concurrent_prefix_hits (hits == cold), then
#     preempt_under_load (SIGUSR1 to this launch's recorded `leoctl serve` PID, which ends the launch); both ranks'
#     logs must show the prefix flush;
# 10. report: ClickHouse rows of the session (rank 0, with `concurrency`), tools/concurrency-report.py -> summary.md.
# Outputs in <state>/runs/<stamp>-concurrency-session/: steps.txt, summary.md, client.jsonl (every client record),
# runs.txt (each bench and launch run dir), phases.jsonl, mem-{a,b}.jsonl (host-a = the other host, rank 0; host-b =
# this host, rank 1), clickhouse-requests.jsonl, client-<phase>.out, serve-<phase>.{jsonl,out}, bench-<name>.*.
# A cooperative `leoctl serve` may stay registered: `acquire` preempts it, and the session serves on its own HTTP
# port (PORT, default 18090, set in leo.toml for the session) beside the service's front. Nothing is killed by
# pattern, and we do not sweep ranks with `leoctl stop`: each launch stops by
# SIGTERM to its recorded `leoctl serve` PID (or the drain), the samplers by their recorded PIDs.
set -u
DRY=0
if [ "${1:-}" = --dry-run ]; then DRY=1; shift; fi
WS=${1:?usage: $0 [--dry-run] <worktree> <ssh alias of the other host>}
REMOTE=${2:?usage: $0 [--dry-run] <worktree> <ssh alias of the other host>}
L=$(command -v leoctl) || { echo 'no leoctl on PATH (tools/install.sh)' >&2; exit 1; }
DATA=$(case "${XDG_DATA_HOME-}" in (/*) printf %s "$XDG_DATA_HOME";; (*) printf %s "$HOME/.local/share";; esac)/leo
STATE=$(case "${XDG_STATE_HOME-}" in (/*) printf %s "$XDG_STATE_HOME";; (*) printf %s "$HOME/.local/state";; esac)/leo
CONF=${LEO_CONFIG:-$(case "${XDG_CONFIG_HOME-}" in (/*) printf %s "$XDG_CONFIG_HOME";; (*) printf %s "$HOME/.config";; esac)/leo/leo.toml}
PORT=${PORT:-18090}
URL=http://127.0.0.1:$PORT
WORK=$DATA/workloads/workloads.jsonl
MAX_SEQ=${MAX_SEQ:-6}
GRACE=${GRACE:-3}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 $REMOTE"
# shellcheck source=tools/text-only-args.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/text-only-args.sh"
# shellcheck source=tools/session-lease.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/session-lease.sh"
OFF="--prefix-mem-gib 0 --prefix-ssd-gib 0"
S=$STATE/runs/$(date -u +%Y%m%dT%H%M%SZ)-concurrency-session
SINCE=$(date -u +%Y-%m-%dT%H:%M:%SZ)
case $MAX_SEQ in ''|*[!0-9]*|0*) echo "MAX_SEQ must be a positive integer without leading zeros" >&2; exit 2 ;; esac
BATCH_FROM=$((10#$MAX_SEQ + 1))
case $GRACE in ''|*[!0-9]*) echo "GRACE must be whole seconds" >&2; exit 2 ;; esac

if [ $DRY = 1 ]; then
  echo "# dry run: every command of the live session, in order (nothing runs), with"
  echo "# WS=$WS L=$L SSH='$SSH' CONF=$CONF S=$S MAX_SEQ=$MAX_SEQ BATCH_FROM=$BATCH_FROM GRACE=$GRACE"
  echo "# first: $L --json lease verify   # the attach lease (tools/session-lease.sh), kept in $S/lease.jsonl"
else
  LEASE=$(session_lease "$L" "--timeout 3600 --duration 3600 -- bash $0 $WS $REMOTE") || exit 2
  mkdir -p "$S"
  printf '%s\n' "$LEASE" > "$S/lease.jsonl"
fi
cd "$WS" || exit 1

# x CMD: run CMD (a shell string, so redirections and pipes work) or, dry, print it
x() { if [ $DRY = 1 ]; then printf '%s\n' "$1"; else eval "$1"; fi; }
step() { if [ $DRY = 1 ]; then echo; echo "## $1"; else echo "== $1 $(date -u +%FT%TZ)" | tee -a "$S/steps.txt"; fi; }
rc() { [ $DRY = 1 ] || echo "rc=$1" | tee -a "$S/steps.txt"; }
note() { [ $DRY = 1 ] || echo "$*" | tee -a "$S/steps.txt"; }
# ev FILE EVENT: print the last matching v1 event; a partial line during a live write is ignored.
ev() { [ -r "$1" ] || return 0; jq -Rc --arg e "$2" 'fromjson? | select(type == "object" and .schema == 1 and .event == $e)' "$1" | tail -1; }
bounded() { local s=$1; shift; perl -e 'alarm shift; exec @ARGV or die "exec: $!"' "$s" "$@"; }
edge() { echo "{\"phase\":\"$1\",\"edge\":\"$2\",\"t_ms\":$(date +%s)000}" >> "$S/phases.jsonl"; }
# the bench run dir recorded for this build under NAME
ref() { cat "$REFS/$1"; }

SERVE_PID= MEM_B_PID= MEM_A_PID= CONF_CHANGED=0 SYNCED=0
cleanup() {
  local code=$?
  trap - EXIT
  if [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; then
    note "cleanup: stopping the launch"
    stop_serve cleanup
  fi
  for p in $MEM_B_PID $MEM_A_PID; do kill -TERM "$p" 2>/dev/null; wait "$p" 2>/dev/null; done
  if [ "$CONF_CHANGED" = 1 ]; then
    cp "$S/leo.toml.before" "$CONF" && note "cleanup: leo.toml restored"
  fi
  # the sync records the config: sync again when the session synced the edited one
  if [ "$SYNCED" = 1 ]; then
    bounded 600 env PATH="$PWD/target/release:$PATH" "$L" sync > "$S/sync-restore.log" 2>&1
    note "cleanup: sync after the restore rc=$?"
  fi
  note "exit=$code session=$S"
  exit "$code"
}
if [ $DRY = 0 ]; then
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'exit 129' HUP
fi

step prerequisites
if [ -z "${TB:-}" ]; then
  x "TB=\$(cargo test --release -p leo-rank --test http_e2e --no-run --message-format=json 2>/dev/null | jq -r 'select(.executable != null and .target.name == \"http_e2e\") | .executable' | tail -1)"
fi
x "[ -x \"\$TB\" ] || { note \"no http_e2e test binary (\$TB)\"; exit 1; }; note \"TB=\$TB\""
x '[ -s "$WORK" ] || { note "missing $WORK"; exit 1; }'
x 'tools/link-aliases.sh "$PWD/target/release" || { note "target/release has no usable leo (cargo build --release -p leo)"; exit 1; }'
x '[ -L "$L" ] && [ "$(readlink "$L")" = leo ] || { note "$L is not an alias symlink to leo (an install from before the multicall executable): run the first migration first (tools/install.sh, then leoctl sync in an acquire; docs/ops.md section 2)"; exit 1; }'
x '"$L" status --json > "$S/status.jsonl"; note "service: $(jq -c '\''select(.schema == 1 and .event == "status") | .service'\'' "$S/status.jsonl")"'
x 'for h in this other; do if [ $h = this ]; then o=$(lsof -nP -iTCP:$PORT -sTCP:LISTEN 2>/dev/null); else o=$($SSH "lsof -nP -iTCP:$PORT -sTCP:LISTEN" 2>/dev/null); fi; [ -z "$o" ] || { note "port $PORT is in use on the $h host: $o"; exit 1; }; done'

step config
x 'cp "$CONF" "$S/leo.toml.before" && CONF_CHANGED=1 && python3 tools/concurrency-report.py set-max-sequences "$CONF" "$MAX_SEQ" && python3 tools/concurrency-report.py set-http-port "$CONF" "$PORT" && python3 tools/batching-report.py serve-keys "$CONF" "$BATCH_FROM" "$BATCH_FROM"; r=$?; rc $r; diff "$S/leo.toml.before" "$CONF" | tee -a "$S/steps.txt"; [ $r -eq 0 ] || exit 1'

step clickhouse-schema
x 'tools/clickhouse-apply.sh > "$S/clickhouse-apply.out" 2>&1; r=$?; rc $r; [ $r -eq 0 ] || { note "the ClickHouse schema did not apply (see clickhouse-apply.out); stopping"; exit 1; }'

step sync
x 'cp "$STATE/install.txt" "$S/install-before.txt"'
x 'SYNCED=1; bounded 600 env PATH="$PWD/target/release:$PATH" "$L" sync > "$S/sync.log" 2>&1; r=$?; rc $r; [ $r -eq 0 ] || { note "sync failed; stopping"; exit 1; }'
x 'cp "$STATE/install.txt" "$S/install-after.txt"'
x 'BUILD=$(awk '\''$1 == "file" && ($2 == "leo" || $2 == "leo-rank") {print $3}'\'' "$STATE/install.txt"); [ -n "$BUILD" ] || { note "no build id (file leo) in install.txt"; exit 1; }; REFS=$STATE/runs/concurrency-refs/$BUILD; mkdir -p "$REFS"; note "build $BUILD, references in $REFS"'
x 'git -C "$WS" rev-parse HEAD > "$S/git-rev.txt"; git -C "$WS" status --short >> "$S/git-rev.txt"'
x '{ echo "## this host"; df -h ~; echo "## other host"; $SSH '\''df -h ~'\''; } > "$S/df.txt" 2>&1'
x 'note "iogpu.disable_wired_collector this=$(sysctl -n iogpu.disable_wired_collector) other=$($SSH '\''sysctl -n iogpu.disable_wired_collector'\'') (want 1)"'

step mem-sample
# each sampler ends itself after 3600 s; at the report its recorded PID gets SIGTERM (for host-a: the local ssh
# client, whose end closes the remote sampler's pipe)
x 'python3 tools/mem-sample.py --interval 2 --duration 3600 > "$S/mem-b.jsonl" 2> "$S/mem-b.err" & MEM_B_PID=$!; echo "$MEM_B_PID" > "$S/mem-b.pid"'
x '$SSH '\''python3 - --interval 2 --duration 3600'\'' < tools/mem-sample.py > "$S/mem-a.jsonl" 2> "$S/mem-a.err" & MEM_A_PID=$!; echo "$MEM_A_PID" > "$S/mem-a.pid"'

# bench NAME ARGS: a bench run of this build, reused when recorded for it
bench() {
  local name=$1 args=$2
  step "bench-$name"
  x "if [ -s \"\$REFS/$name\" ] && [ -d \"\$(ref $name)\" ]; then note \"bench-$name: reusing \$(ref $name)\"; else edge bench-$name start; bounded 1800 \"\$L\" run --json --label conc-$name -- bench $args > \"\$S/bench-$name.jsonl\" 2> \"\$S/bench-$name.out\"; r=\$?; rc \$r; edge bench-$name end; d=\$(ev \"\$S/bench-$name.jsonl\" exited | jq -r '.run_dir // empty'); if [ \$r -eq 0 ] && [ -n \"\$d\" ]; then echo \"\$d\" > \"\$REFS/$name\"; else note \"bench-$name failed; stopping\"; exit 1; fi; fi; echo \"bench-$name=\$(ref $name)\" >> \"\$S/runs.txt\""
}
bench d5-128 "--configs d5 --identity --regression-prompts --identity-config d5 --warmup 1 --reps 5 --prompt-tokens 128 --tokens 256"
bench d5-2k "--configs d5 --warmup 1 --reps 5 --prompt-tokens 2048 --tokens 256"
bench d5-work "--configs d5 --reps 0 --prompts-jsonl $WORK --prompts-limit 12 --prompts-tokens 512 --prompts-configs d5"
bench plain-128 "--configs plain --identity --regression-prompts --identity-config plain --warmup 1 --reps 5 --prompt-tokens 128 --tokens 256"
bench plain-work "--configs plain --reps 0 --prompts-jsonl $WORK --prompts-limit 3 --prompts-tokens 512 --prompts-configs plain"

# serve PHASE ARGS: leoctl serve in the background (its PID recorded), waiting for its ready event
serve() {
  local phase=$1 args="$(text_only_args "$PWD/target/release") $2"
  step "serve-$phase"
  x "edge $phase start; \$L serve --json --label conc-$phase -- $args > \"\$S/serve-$phase.jsonl\" 2> \"\$S/serve-$phase.out\" & SERVE_PID=\$!; echo \"\$SERVE_PID\" > \"\$S/serve-$phase.pid\""
  x "for _ in \$(seq 1 1200); do [ -n \"\$(ev \"\$S/serve-$phase.jsonl\" ready)\" ] && break; kill -0 \"\$SERVE_PID\" 2>/dev/null || break; sleep 0.1; done"
  x "[ -n \"\$(ev \"\$S/serve-$phase.jsonl\" ready)\" ] && curl -sf -m 5 $URL/v1/models > /dev/null || { note 'serve-$phase is not ready; stopping'; exit 1; }; note \"serve-$phase ready (pid \$SERVE_PID)\""
}
# client PHASE TEST [VAR=VALUE ...]: one ignored http_e2e test against the launch
client() {
  local phase=$1 test=$2; shift 2
  step "client-$phase $test $*"
  x "bounded 1800 env $* LEO_E2E_URL=$URL LEO_E2E_OUT=\"\$S/client.jsonl\" LEO_E2E_SAMPLED=\"\$S/sampled\" LEO_E2E_PREFIX_REF=\"\$S/prefix-ref\" LEO_E2E_WORKLOADS=\"\$WORK\" \"\$TB\" --ignored --exact $test --nocapture --test-threads=1 >> \"\$S/client-$phase.out\" 2>&1; rc \$?"
}
# logs PHASE: the launch's run dir, and both rank logs' error lines (informational)
logs() {
  local phase=$1
  x "d=\$(ev \"\$S/serve-$phase.jsonl\" ready | jq -r '.run_dir // empty'); echo \"serve-$phase=\$d\" >> \"\$S/runs.txt\"; note \"serve-$phase run dir \$d\""
  x "for r in 0 1; do note \"rank\$r error lines: \$(perl -pe 's/\\e\\[[0-9;]*m//g' \"\$d/rank\$r/log\" 2>/dev/null | grep -ciE 'error|panic|abort|desync')\"; done"
}
# stop_serve NAME: SIGTERM to the recorded `leoctl serve` PID (it stops both ranks), then wait up to 120 s
stop_serve() {
  kill -TERM "$SERVE_PID" 2>/dev/null
  for _ in $(seq 1 1200); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 0.1; done
  if kill -0 "$SERVE_PID" 2>/dev/null; then note "stop-$1: leoctl serve (pid $SERVE_PID) still up after 120 s"; return 1; fi
  wait "$SERVE_PID" 2>/dev/null
  return 0
}
# exited PHASE: the launch's exited event (exit code, phase, each rank's exit code)
exited() { note "serve-$1 exited: $(ev "$S/serve-$1.jsonl" exited | jq -c '{exit_code, phase, ranks}')"; }
# finish PHASE: stop the serve, check its exited event
finish() {
  local phase=$1
  step "stop-$phase"
  x "stop_serve $phase; rc \$?; exited $phase; SERVE_PID=; edge $phase end"
  logs "$phase"
}

D5="LEO_E2E_CONFIG=leo@d5 LEO_E2E_BENCH=\$(ref d5-128) LEO_E2E_BENCH_WORK=\$(ref d5-work)"
PLAIN="LEO_E2E_CONFIG=leo LEO_E2E_BENCH=\$(ref plain-128) LEO_E2E_BENCH_WORK=\$(ref plain-work)"

serve d5-off "$OFF"
client d5-off served_equals_bench "$D5"
client d5-off sampled_request "$D5"
client d5-off concurrent_equals_bench "$D5" LEO_E2E_STREAMS=4
client d5-off concurrent_equals_bench "$D5" LEO_E2E_STREAMS="$MAX_SEQ"
client d5-off concurrent_prefix_hits "$D5"
client d5-off http_speed "$D5" LEO_E2E_BENCH_2K="\$(ref d5-2k)" LEO_E2E_LONG=1
client d5-off concurrent_speed "$D5" LEO_E2E_SPEED_STREAMS="1,2,4,$MAX_SEQ"
client d5-off cancel_under_load "$D5"
finish d5-off

serve plain-off "--decode plain $OFF"
client plain-off sampled_request "$PLAIN"
client plain-off http_speed "$PLAIN"
finish plain-off

serve d5-on "--drain-grace $GRACE"
client d5-on concurrent_prefix_hits "$D5"
client d5-on preempt_under_load "$D5" LEO_E2E_DRAIN_PID="\$SERVE_PID" LEO_E2E_DRAIN_GRACE_S="$GRACE"
step drain-end
# the drain ends the launch; a launcher still up after 60 s is stopped
x 'for _ in $(seq 1 600); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 0.1; done; if kill -0 "$SERVE_PID" 2>/dev/null; then note "the launch did not end after the drain: stopping it"; stop_serve d5-on; else wait "$SERVE_PID"; note "serve-d5-on ended by the drain: exit=$?"; fi; exited d5-on; SERVE_PID=; edge d5-on end'
logs d5-on
x 'note "flush_rank0=$(perl -pe '\''s/\e\[[0-9;]*m//g'\'' "$d/rank0/log" 2>/dev/null | grep -c "prefix cache flushed") flush_rank1=$(perl -pe '\''s/\e\[[0-9;]*m//g'\'' "$d/rank1/log" 2>/dev/null | grep -c "prefix cache flushed")"'

step report
x 'for p in $MEM_B_PID $MEM_A_PID; do kill -TERM "$p" 2>/dev/null; wait "$p" 2>/dev/null; done; MEM_B_PID= MEM_A_PID='
x 'sleep 5; python3 tools/concurrency-report.py clickhouse "$SINCE" "$S/clickhouse-requests.jsonl" > "$S/clickhouse.out" 2>&1; rc $?'
x '{ $L status; vm_stat; } > "$S/status-after.txt" 2>&1'
x 'python3 tools/concurrency-report.py "$S" > "$S/summary.md" 2> "$S/report.err"; rc $?; cat "$S/summary.md"'
x 'note "session $S done"'
