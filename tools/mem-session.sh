#!/bin/bash
# Prefill memory sessions: ONE `leoctl acquire` per phase on the lock host, one served launch with --mem-trace, natural
# text requests (tools/mem-client.py) and both Macs' memory sampled (tools/mem-sample.py), then tools/mem-report.py.
# Each phase is about 2-5 minutes of occupancy [est.]; run phases back to back, not in one longer lease.
#
# Before (on the lock host, in the worktree; outside any lease):
#   CARGO_BUILD_JOBS=6 cargo build --release -p leo && tools/link-aliases.sh target/release
# Then, per phase:
#   leoctl acquire --hosts all --timed exclusive --shm attach --timeout 900 --duration 300 -- \
#     bash tools/mem-session.sh <phase> "$PWD" <ssh alias of the other host>
#   bash tools/mem-session.sh --dry-run <phase> <worktree> <alias>     # prints every command, runs nothing
#
# Phases (each is one launch; every request decodes 256 tokens sampled at temperature 1.0, top_p 0.95):
#   s1a   cold 40,632-token miss; warm 40,632 miss (other text); warm 40,632 + 512 hit; warm 2K; concurrent 40K + 2K
#   s1b   cold 2K; cold 128K miss
#   s1c   cold 16K
#   s2    cold 40,632; warm 40,632 hit (same ids + 512); cold-ish 128K: for a build with a smaller MLX_CACHE_LIMIT
#         (BUILD_DIR=<its release dir>; record the limit in LABEL)
#   s3    admission under pressure on this host (the lock host, rank 1): a cold 40,632 fills the MLX cache, then a ballast
#         (tools/mem-ballast.py) takes raw available down to PRESS_RAW (default 29.7 GB, the reported incident's) under a
#         24.5 GB watchdog that stops only the ballast PID, and the 40,632-token request is sent as a miss, then as a hit
#         (+512 tokens), then a 200,000-token prompt (beyond the envelope: refused); a second ballast takes raw to
#         PRESS_TIGHT (default 28.2 GB) and the 40,632 is sent again (refused). The ranks' admission memory lines go to
#         rank0-memory.log and rank1-memory.log.
#   deep  the prefix hits past 131,072 tokens whose memory sets the prices of deep hits (docs/ops.md, "Hits past the
#         envelope"), 64 tokens each, without --mem-trace, which waits after every half-layer. Needs TOKENIZER, and the build
#         described there (one cache limit, trial prices)
#   probe cold 2K, then warm 2K (a quick check that the session works)
# Environment: BUILD_DIR (default <worktree>/target/release: the build under test), LABEL (default the phase),
# SERVE_ARGS (extra serve arguments after `--mem-trace --prefix-ssd-gib 0`; the decode mode is the serve default),
# TOKENIZER (a tokenizer.json, with the python `tokenizers` package on the client's host: exact prompt lengths; else
# (CLIENT_PY: that python, e.g. a venv's; IDS_CACHE: a file that keeps the tokenized corpus between phases)
# the prompts are text of about that many tokens and usage.prompt_tokens is what counts),
# TAIL=S (default 3: seconds sampled after the last request; use 35 to watch released pages return),
# BALLAST=GB@this|other (hold that much anonymous memory on that Mac for the run, under a 24.5 GB watchdog).
#
# SAFETY: the prefix SSD tier is always off here (`--prefix-ssd-gib 0`): its directory is keyed by the layout, not
# the build, so a test build's janitor would delete another build's blocks. Nothing is stopped but this script's own
# launch (SIGTERM to its recorded `leoctl serve` PID) and samplers (their recorded PIDs). At exit a trap syncs the
# standing install (~/.cargo/bin) back to both Macs and compares install.txt with the one before.
#
# Outputs in <state>/runs/<stamp>-mem-<phase>/: steps.txt, report.md, client.jsonl (every request, with its phase),
# runs.txt, phases.jsonl, mem-{a,b}.jsonl (host-a = the other host, rank 0; host-b = this host, rank 1),
# install-{before,after,restored}.txt, serve-<phase>.{jsonl,out}, status-*.txt.
set -u
DRY=0
if [ "${1:-}" = --dry-run ]; then DRY=1; shift; fi
PHASE=${1:?usage: $0 [--dry-run] <phase> <worktree> <ssh alias of the other host>}
WS=${2:?usage: $0 [--dry-run] <phase> <worktree> <ssh alias of the other host>}
REMOTE=${3:?usage: $0 [--dry-run] <phase> <worktree> <ssh alias of the other host>}
# shellcheck source=tools/text-only-args.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/text-only-args.sh"
# shellcheck source=tools/session-lease.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/session-lease.sh"
L=$(command -v leoctl) || { echo 'no leoctl on PATH (tools/install.sh)' >&2; exit 1; }
STATE=$(case "${XDG_STATE_HOME-}" in (/*) printf %s "$XDG_STATE_HOME";; (*) printf %s "$HOME/.local/state";; esac)/leo
CONF=${LEO_CONFIG:-$(case "${XDG_CONFIG_HOME-}" in (/*) printf %s "$XDG_CONFIG_HOME";; (*) printf %s "$HOME/.config";; esac)/leo/leo.toml}
BUILD_DIR=${BUILD_DIR:-$WS/target/release}
LABEL=${LABEL:-$PHASE}
SERVE_ARGS=${SERVE_ARGS:-}
TOKENIZER=${TOKENIZER:-}
CLIENT_PY=${CLIENT_PY:-python3}
IDS_CACHE=${IDS_CACHE:-}
BALLAST=${BALLAST:-}
PRESS_RAW=${PRESS_RAW:-29.7}
PRESS_TIGHT=${PRESS_TIGHT:-28.2}
TAIL=${TAIL:-3}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 $REMOTE"
STANDING=$HOME/.cargo/bin
PORT=$(awk '/^\[ports\]/ {p=1; next} /^\[/ {p=0} p && $1 == "http" {print $3; exit}' "$CONF" 2>/dev/null)
PORT=${PORT:-18080}
URL=http://127.0.0.1:$PORT
S=$STATE/runs/$(date -u +%Y%m%dT%H%M%SZ)-mem-$PHASE
TOK=
[ -z "$TOKENIZER" ] || TOK="--tokenizer $TOKENIZER ${IDS_CACHE:+--ids-cache $IDS_CACHE}"

# the requests of a phase: arguments of tools/mem-client.py, one launch
case $PHASE in
  s1a) REQS="cold40k=40632@1 warm40k-miss=40632@2 warm40k-hit=40632@2:512 warm2k=2k@3 conc=40632@4+2k@5" ;;
  s1b) REQS="cold2k=2k@1 cold128k=128k@2" ;;
  s1c) REQS="cold16k=16k@1" ;;
  s2) REQS="cold40k=40632@1 warm40k-hit=40632@1:512 cold128k=128k@2" ;;
  deep) # a context grown in 16K steps, and the hits to measure, each with text the context has not read
    step16k() { local n; for n in $(seq "$1" 16128 "$2"); do printf 'to%s=%s@1:16128 ' $((n + 16128)) "$n"; done; }
    REQS="to16129=16129@1 $(step16k 16129 145153)"
    REQS+="pair1=161281@1:8154@3+pair2=161281@1:8142@4+queued=129025@1:8184@5 "
    REQS+="$(step16k 161281 201601)at217728=217729@1:16384@6 $(step16k 217729 233857)"
    REQS+="at249984=249985@1:16256@7 to266113=249985@1:16128 mid=262017@1:2024@8 low=262017@1:576@2" ;;
  probe) REQS="cold2k=2k@1 warm2k=2k@2" ;;
  s3) REQS="(staged: see the s3 stages below)" ;;
  *) echo "unknown phase $PHASE (s1a s1b s1c s2 s3 deep probe)" >&2; exit 2 ;;
esac
TRACE=--mem-trace MAX_TOKENS=256
if [ "$PHASE" = deep ]; then
  TRACE= MAX_TOKENS=64
  [ -n "$TOKENIZER" ] || { echo 'phase deep needs TOKENIZER: its hits have exact lengths' >&2; exit 2; }
fi
case $BALLAST in ''|[0-9]*@this|[0-9]*@other) ;; *) echo "BALLAST=GB@this|other" >&2; exit 2 ;; esac

if [ $DRY = 1 ]; then
  echo "# dry run: every command of the live session, in order (nothing runs), with"
  echo "# WS=$WS L=$L SSH='$SSH' CONF=$CONF S=$S BUILD_DIR=$BUILD_DIR URL=$URL PHASE=$PHASE LABEL=$LABEL"
  echo "# first: $L --json lease verify   # the attach lease (tools/session-lease.sh), kept in $S/lease.jsonl"
else
  LEASE=$(session_lease "$L" "--timeout 900 --duration 300 -- bash $0 $PHASE $WS $REMOTE") || exit 2
  mkdir -p "$S"
  printf '%s\n' "$LEASE" > "$S/lease.jsonl"
fi
cd "$WS" || exit 1

x() { if [ $DRY = 1 ]; then printf '%s\n' "$1"; else eval "$1"; fi; }
step() { if [ $DRY = 1 ]; then echo; echo "## $1"; else echo "== $1 $(date -u +%FT%TZ)" | tee -a "$S/steps.txt"; fi; }
rc() { [ $DRY = 1 ] || echo "rc=$1" | tee -a "$S/steps.txt"; }
note() { [ $DRY = 1 ] || echo "$*" | tee -a "$S/steps.txt"; }
ev() { [ -r "$1" ] || return 0; jq -Rc --arg e "$2" 'fromjson? | select(type == "object" and .schema == 1 and .event == $e)' "$1" | tail -1; }
bounded() { local s=$1; shift; perl -e 'alarm shift; exec @ARGV or die "exec: $!"' "$s" "$@"; }
edge() { echo "{\"phase\":\"$1\",\"edge\":\"$2\",\"t_ms\":$(python3 -c 'import time; print(int(time.time()*1000))')}" >> "$S/phases.jsonl"; }

SERVE_PID= MEM_B_PID= MEM_A_PID= BALLAST_PID= SYNCED=0 PRESS_PIDS=
stop_serve() {
  kill -TERM "$SERVE_PID" 2>/dev/null
  for _ in $(seq 1 1200); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 0.1; done
  if kill -0 "$SERVE_PID" 2>/dev/null; then note "stop: leoctl serve (pid $SERVE_PID) still up after 120 s"; return 1; fi
  wait "$SERVE_PID" 2>/dev/null
  return 0
}
cleanup() {
  local code=$?
  trap - EXIT
  if [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; then note "cleanup: stopping the launch"; stop_serve; fi
  if [ -n "$BALLAST_PID" ]; then
    if [ "$BALLAST_HOST" = this ]; then kill -TERM "$BALLAST_PID" 2>/dev/null; else $SSH "kill -TERM $BALLAST_PID" 2>/dev/null; fi
  fi
  for p in $MEM_B_PID $MEM_A_PID $PRESS_PIDS; do kill -TERM "$p" 2>/dev/null; wait "$p" 2>/dev/null; done
  # the standing install back on both Macs (the session synced the build under test)
  if [ "$SYNCED" = 1 ]; then
    bounded 600 env PATH="$STANDING:$PATH" "$L" sync > "$S/sync-restore.log" 2>&1
    note "cleanup: sync of the standing install rc=$?"
    cp "$STATE/install.txt" "$S/install-restored.txt"
    if diff -q <(grep -v "^synced:" "$S/install-before.txt") <(grep -v "^synced:" "$S/install-restored.txt") > /dev/null; then note "install.txt restored: same as before"
    else note "WARNING: install.txt differs from before the session (see install-before.txt, install-restored.txt)"; fi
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
x '[ -x "$BUILD_DIR/leo" ] || { note "no $BUILD_DIR/leo (cargo build --release -p leo)"; exit 1; }'
x 'tools/link-aliases.sh "$BUILD_DIR" || { note "$BUILD_DIR has no usable leo"; exit 1; }'
x '[ -L "$L" ] && [ "$(readlink "$L")" = leo ] || { note "$L is not an alias symlink to leo: run tools/install.sh first"; exit 1; }'
x '"$L" status > "$S/status-before.txt" 2>&1; "$L" quiet status > "$S/quiet-before.txt" 2>&1; note "quiet: $(head -1 "$S/quiet-before.txt")"'
x 'for h in this other; do if [ $h = this ]; then o=$(lsof -nP -iTCP:$PORT -sTCP:LISTEN 2>/dev/null); else o=$($SSH "lsof -nP -iTCP:$PORT -sTCP:LISTEN" 2>/dev/null); fi; [ -z "$o" ] || { note "port $PORT is in use on the $h host: $o"; exit 1; }; done'
x 'for h in this other; do if [ $h = this ]; then a=$(python3 tools/mem-sample.py --duration 0.1 | head -1); else a=$($SSH python3 - --duration 0.1 < tools/mem-sample.py | head -1); fi; note "$h host $(printf %s "$a" | jq -c "{avail_gb, file_backed_gb, wired_gb}")"; done'

step sync
x 'cp "$STATE/install.txt" "$S/install-before.txt"'
x 'SYNCED=1; bounded 600 env PATH="$BUILD_DIR:$PATH" "$L" sync > "$S/sync.log" 2>&1; r=$?; rc $r; [ $r -eq 0 ] || { note "sync failed; stopping"; exit 1; }'
x 'cp "$STATE/install.txt" "$S/install-after.txt"; git -C "$WS" rev-parse HEAD > "$S/git-rev.txt"; git -C "$WS" status --short >> "$S/git-rev.txt"'
x 'note "iogpu.disable_wired_collector this=$(sysctl -n iogpu.disable_wired_collector) other=$($SSH '\''sysctl -n iogpu.disable_wired_collector'\'') (want 1)"'

step mem-sample
if [ -n "$BALLAST" ]; then
  GBN=${BALLAST%@*}; BALLAST_HOST=${BALLAST#*@}
  step "ballast $GBN GB on the $BALLAST_HOST Mac (a watchdog sampler at 24.5 GB kills only the ballast PID)"
  x 'if [ "$BALLAST_HOST" = this ]; then python3 tools/mem-ballast.py "$GBN" --duration 900 > "$S/ballast.out" 2>&1 & BALLAST_PID=$!; else $SSH "cat > /tmp/mem-ballast.py" < tools/mem-ballast.py; BALLAST_PID=$($SSH "python3 /tmp/mem-ballast.py $GBN --duration 900 > /dev/null 2>&1 < /dev/null & echo \$!"); fi; echo "$BALLAST_PID" > "$S/ballast.pid"'
  # the pages are touched at about 5 GB/s [est.]: wait for them
  x 'sleep $(( ${GBN%.*} / 4 + 3 ))'
fi
KILL_B= KILL_A=
[ "${BALLAST_HOST:-}" = this ] && KILL_B="--floor 24.5 --kill $BALLAST_PID"
[ "${BALLAST_HOST:-}" = other ] && KILL_A="--floor 24.5 --kill $BALLAST_PID"
x 'python3 tools/mem-sample.py --interval 0.25 --fast 3 --duration 900 $KILL_B > "$S/mem-b.jsonl" 2> "$S/mem-b.err" & MEM_B_PID=$!; echo "$MEM_B_PID" > "$S/mem-b.pid"'
x '$SSH "python3 - --interval 0.25 --fast 3 --duration 900 $KILL_A" < tools/mem-sample.py > "$S/mem-a.jsonl" 2> "$S/mem-a.err" & MEM_A_PID=$!; echo "$MEM_A_PID" > "$S/mem-a.pid"'

step "serve-$PHASE"
x "edge $PHASE start; \"\$L\" serve --json --label mem-$LABEL -- $(text_only_args "$BUILD_DIR") $TRACE --prefix-ssd-gib 0 $SERVE_ARGS > \"\$S/serve-$PHASE.jsonl\" 2> \"\$S/serve-$PHASE.out\" & SERVE_PID=\$!; echo \"\$SERVE_PID\" > \"\$S/serve-$PHASE.pid\""
x "for _ in \$(seq 1 3000); do [ -n \"\$(ev \"\$S/serve-$PHASE.jsonl\" ready)\" ] && break; kill -0 \"\$SERVE_PID\" 2>/dev/null || break; sleep 0.1; done"
x "[ -n \"\$(ev \"\$S/serve-$PHASE.jsonl\" ready)\" ] && curl -sf -m 5 \$URL/v1/models > /dev/null || { note 'serve-$PHASE is not ready; stopping'; exit 1; }; note \"serve-$PHASE ready (pid \$SERVE_PID)\""
# let the first idle memory sample land (rank 0 samples about once a second while idle)
x 'sleep 3'

# client SPECS: one mem-client invocation (requests in order), its lines tagged with the phase
client() {
  x "bounded 900 $CLIENT_PY tools/mem-client.py --url \$URL --max-tokens $MAX_TOKENS $TOK $1 2>> \"\$S/client.err\" | jq -c --arg p $PHASE '. + {phase: \$p}' >> \"\$S/client.jsonl\"; rc \${PIPESTATUS[0]}"
}
# pressure N TARGET_GB: a ballast on this Mac (sized from its raw available now) taking raw available to TARGET_GB,
# and a watchdog sampler that stops that ballast PID (only) when raw available falls below 24.5 GB
pressure() {
  step "pressure $1: raw available to $2 GB"
  x "RAW=\$(python3 tools/mem-sample.py --duration 0.1 | head -1 | jq .avail_gb); GBN=\$(python3 -c \"print(round(\$RAW - $2 + 14, 1))\"); note \"raw \$RAW GB, ballast \$GBN GB\"; python3 tools/mem-ballast.py \$GBN --until-raw $2 --duration 400 > \"\$S/ballast-$1.out\" 2>&1 & BP=\$!; echo \$BP > \"\$S/ballast-$1.pid\"; python3 tools/mem-sample.py --interval 0.25 --duration 400 --floor 24.5 --kill \$BP > \"\$S/mem-watchdog-$1.jsonl\" 2>&1 & PRESS_PIDS=\"\$PRESS_PIDS \$! \$BP\""
  x "for _ in \$(seq 1 600); do grep -q ballast \"\$S/ballast-$1.out\" 2>/dev/null && break; sleep 0.1; done; sleep 6; note \"raw after the ballast: \$(python3 tools/mem-sample.py --duration 0.1 | head -1 | jq .avail_gb) GB\""
}

if [ "$PHASE" = s3 ]; then
  step "stage 1: the cache warm"
  client "warm40k=40632@1"
  x 'sleep 4'
  pressure 1 "$PRESS_RAW"
  step "stage 2: the 40,632-token request as a miss, as a hit, and a 200,000-token prompt"
  client "miss40k=40632@7 hit40k=40632@7:512 over200k=200000@6"
  x 'sleep 3'
  pressure 2 "$PRESS_TIGHT"
  step "stage 3: the 40,632-token request under the tighter ballast"
  client "tight40k=40632@8"
  x 'sleep 3'
else
  step "requests $REQS"
  # each request line gets the phase; a failing client does not stop the rest
  client "$REQS"
fi
x "sleep $TAIL"

step "stop-$PHASE"
x "stop_serve; rc \$?; note \"serve-$PHASE exited: \$(ev \"\$S/serve-$PHASE.jsonl\" exited | jq -c '{exit_code, phase, ranks}')\"; SERVE_PID=; edge $PHASE end"
x "d=\$(ev \"\$S/serve-$PHASE.jsonl\" ready | jq -r '.run_dir // empty'); echo \"serve-$PHASE=\$d\" >> \"\$S/runs.txt\"; note \"run dir \$d\""
x "d=\$(ev \"\$S/serve-$PHASE.jsonl\" ready | jq -r '.run_dir // empty'); for r in 0 1; do grep -a -E 'admission memory|cache limit lowered|idle memory sample' \"\$d/rank\$r/log\" > \"\$S/rank\$r-memory.log\"; done"

step report
x 'for p in $MEM_B_PID $MEM_A_PID; do kill -TERM "$p" 2>/dev/null; wait "$p" 2>/dev/null; done; MEM_B_PID= MEM_A_PID='
x '"$L" status > "$S/status-after.txt" 2>&1; "$L" quiet status > "$S/quiet-after.txt" 2>&1; vm_stat > "$S/vm_stat-after.txt"'
x 'python3 tools/mem-report.py "$S" --date "$(date -u +%F)" > "$S/report.md" 2> "$S/report.err"; rc $?; cat "$S/report.md"'
x 'note "session $S done (the exit trap syncs the standing install back)"'
