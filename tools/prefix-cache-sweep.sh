#!/bin/bash
# Prefix-cache sweep: ONE `leoctl acquire` session on the lock host, from the leo worktree (about 6 min [est.]), with the
# tp2-dspark segment resident and no cooperative `leoctl serve` alive (its front holds 127.0.0.1:18080 even while
# preempted). The sweep measures from an empty cache without deleting the standing service's: it moves the cache dir it
# measures aside on both Macs (to <dir>.standing-<session>) before its first serve and, at its end (also an abort or a
# signal), parks its own cache as <dir>.sweep-<session> (for --resume-on2, which takes it back; delete it when no
# resume is wanted) and moves the standing one back.
#   cargo test -p leo-rank --test prefix_e2e --no-run          # before the session (prints the test binary)
#   leoctl acquire --hosts all --timed exclusive --shm attach --timeout 900 --duration 1800 -- \
#     bash tools/prefix-cache-sweep.sh "$PWD" <ssh alias of the other host>
#   bash tools/prefix-cache-sweep.sh --dry-run <worktree> <alias>   # prints every command, runs nothing
# Resume (step 5 and the report only, into an existing session dir; the cache is kept, nothing before step 5 reruns):
#   leoctl acquire --hosts all --timed exclusive --shm attach --timeout 900 --duration 1800 -- \
#     bash tools/prefix-cache-sweep.sh --resume-on2 <session dir> "$PWD" <alias>
#   (--dry-run --resume-on2 <session dir> <worktree> <alias> prints it). It syncs and stops unless the installed leo is
#   the session's (another build has another build id, so every SSD block would miss), moves the
#   earlier on2 attempt's files and client.jsonl lines to on2-attempt-<stamp>/, makes sure C's block 1 on rank 1
#   still fails its checksum (corrupts it again otherwise), runs step 5 and rewrites the report over the whole dir.
# TB=<prefix_e2e test binary> skips the cargo lookup; LAYOUT=<layout sha hex> moves aside only that layout's cache dir
# (default: every layout under the data dir's prefix-cache, listed first); W_TOKENS (default 65536) sizes WY's load.
#
# Steps (each logs `== <step> <UTC>` and `rc=<code>` to $S/steps.txt; a failing step does not stop the rest, except
# the prerequisites and the sync):
#  1. sync; install.txt, git rev, `df -h ~` and vm_stat on both Macs, the other host's clock offset; move the cache dir aside on
#     both Macs;
#  2. serve-off (`--prefix-mem-gib 0 --prefix-ssd-gib 0`): the cold references P1-P4, T1 (chat) -> reply, T2, S,
#     sampled, C, Y0 (a 256-token sampled decode: plain, one token per event);
#  3. serve-on (4 GiB memory, 64 GiB SSD): C first (a two-block chain no other case uses), then, once both its block
#     files are on rank 1's SSD, their list; P1 (miss: capture), P2 (memory hit), T1, T2 (hit through turn 1's own
#     block), S (short suffix), sampled (hit), `leoctl status`; then Y0 (no write queued), then WY: W (a fresh
#     W_TOKENS prompt whose insert queues its blocks' SSD writes) with Y (= Y0) queued behind it, while both Macs
#     log when each new block file appears (`prefix-cache-report.py watch`: the write's end; mtimes are LRU stamps);
#     `leoctl status`;
#  4. `leoctl stop`: the flush in both rank logs, stats.json from both Macs; then C's block 1 on rank 1 (the lock host)
#     gets one payload byte flipped (rank 0's copy stays good);
#  5. serve-on again: P3 and T2 (SSD hits), C (rank 0 plans 2 blocks, rank 1 rejects block 1: the vote agrees on 1),
#     P4 (memory after the promotion; after C: no desync); `leoctl status`; stop;
#     stats.json;
#  6. tools/prefix-cache-report.py: the table and gates, also in $S/summary.md.
# Outputs in ~/.local/state/leo/runs/<stamp>-prefix-cache-sweep/: steps.txt, summary.md, client.jsonl (one line per request: tokens,
# logprob bits, usage, TTFT, event times), runs.txt (each launch's run dir and launch -> ready s), status-*.txt,
# stats-<phase>-rank<r>.json, blocks-c-rank1.jsonl, corrupt.txt, watch-wy-rank<r>.jsonl, df/install/git files, each
# step's output; each launch's run dir holds rank{0,1}/{log,prefix.jsonl}.
set -u
DRY=0
RESUME=
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1; shift ;;
    --resume-on2) RESUME=${2:?--resume-on2 takes the session dir}; shift 2 ;;
    *) break ;;
  esac
done
WS=${1:?usage: $0 [--dry-run] [--resume-on2 <session dir>] <worktree> <ssh alias of the other host>}
# the other host (rank 0): its ssh alias from leo.toml's [[hosts]]
REMOTE=${2:?usage: $0 [--dry-run] [--resume-on2 <session dir>] <worktree> <ssh alias of the other host>}
L=$(command -v leoctl) || { echo 'no leoctl on PATH (tools/install.sh)' >&2; exit 1; }
DATA=$(case "${XDG_DATA_HOME-}" in (/*) printf %s "$XDG_DATA_HOME";; (*) printf %s "$HOME/.local/share";; esac)/leo
STATE=$(case "${XDG_STATE_HOME-}" in (/*) printf %s "$XDG_STATE_HOME";; (*) printf %s "$HOME/.local/state";; esac)/leo
URL=http://127.0.0.1:18080
W_TOKENS=${W_TOKENS:-65536}
LAYOUT=${LAYOUT:-}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=5 $REMOTE"
# shellcheck source=tools/text-only-args.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/text-only-args.sh"
# shellcheck source=tools/session-lease.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/session-lease.sh"
OFF="--prefix-mem-gib 0 --prefix-ssd-gib 0"
ON="--prefix-mem-gib 4 --prefix-ssd-gib 64"
if [ -n "$RESUME" ]; then
  S=$(cd "$RESUME" 2>/dev/null && pwd) || { echo "no session dir $RESUME" >&2; exit 2; }
  for f in client.jsonl runs.txt install-after.txt blocks-c-rank1.jsonl; do
    [ -e "$S/$f" ] || { echo "$S has no $f: not a session to resume" >&2; exit 2; }
  done
else
  S=$STATE/runs/$(date -u +%Y%m%dT%H%M%SZ)-prefix-cache-sweep
fi
A=$(date -u +%Y%m%dT%H%M%SZ)   # this run's stamp (a resume's archive and log suffix)

if [ $DRY = 1 ]; then
  echo "# dry run: every command of the live session, in order (nothing runs), with"
  echo "# WS=$WS L=$L SSH='$SSH' S=$S${RESUME:+ (resume on2, stamp $A)}"
  echo "# first: $L --json lease verify   # the attach lease (tools/session-lease.sh), kept in $S/lease-$A.jsonl"
else
  LEASE=$(session_lease "$L" "--timeout 900 --duration 1800 -- bash $0 ${RESUME:+--resume-on2 $S }$WS $REMOTE") || exit 2
  mkdir -p "$S"
  printf '%s\n' "$LEASE" > "$S/lease-$A.jsonl"
fi
cd "$WS" || exit 1

# x CMD: run CMD (a shell string, so redirections and pipes work) or, dry, print it
x() { if [ $DRY = 1 ]; then printf '%s\n' "$1"; else eval "$1"; fi; }
step() { if [ $DRY = 1 ]; then echo; echo "## $1"; else echo "== $1 $(date -u +%FT%TZ)" | tee -a "$S/steps.txt"; fi; }
rc() { [ $DRY = 1 ] || echo "rc=$1" | tee -a "$S/steps.txt"; }
note() { [ $DRY = 1 ] || echo "$*" | tee -a "$S/steps.txt"; }
# ev FILE EVENT: print the last matching v1 event; a partial line during a live write is ignored.
ev() { [ -r "$1" ] || return 0; jq -Rc --arg e "$2" 'fromjson? | select(type == "object" and .schema == 1 and .event == $e)' "$1" | tail -1; }
now() { perl -MTime::HiRes=time -e 'printf "%.3f\n", time'; }
bounded() { local s=$1; shift; perl -e 'alarm shift; exec @ARGV or die "exec: $!"' "$s" "$@"; }
# Remote commands go to ssh as ONE single-quoted string (ssh joins its arguments with spaces and the remote shell
# re-parses them), so the remote command reads exactly as written here. Nothing is killed by pattern on either Mac:
# ranks stop through `leoctl stop`, the block watchers through their stop file.
CACHE='${XDG_DATA_HOME:-${HOME:?}/.local/share}/leo/prefix-cache'   # expanded by the shell that runs it (each Mac's own data dir)
# LGLOB: the layout dirs the sweep reads (LAYOUT's alone when set); LENV: the same for prefix-cache-report.py, on both Macs
if [ -n "$LAYOUT" ]; then
  [[ $LAYOUT =~ ^[0-9a-f]{64}$ ]] || { echo "LAYOUT must be a 64-hex layout sha, not '$LAYOUT'" >&2; exit 2; }
  TARGET="$CACHE/$LAYOUT"
  LGLOB=$LAYOUT
  LENV="LAYOUT=$LAYOUT "
  export LAYOUT
else
  TARGET=$CACHE
  LGLOB='*'
  LENV=
fi
# The standing cache aside and back (each Mac's shell; no single quotes, for ssh). The session id is the session dir's
# name, the same for a resume. RESTORE parks the session's cache and touches TARGET only where the standing one was moved
# aside, so a Mac where the move failed keeps its cache.
ID=$(basename "$S")
STANDING="$TARGET.standing-$ID"
PARKED="$TARGET.sweep-$ID"
ASIDE="if [ -e $TARGET ] && [ ! -e $STANDING ]; then mv $TARGET $STANDING; fi"
UNPARK="if [ -e $PARKED ] && [ ! -e $TARGET ]; then mv $PARKED $TARGET; fi"
RESTORE="if [ -e $STANDING ]; then if [ -e $TARGET ]; then rm -rf $PARKED && mv $TARGET $PARKED; fi && mv $STANDING $TARGET; fi"
SERVE_PID= CACHE_ASIDE=0
# the end of the session (also an abort or a signal): stop a launch still running, then the standing cache back
cleanup() {
  local code=$?
  trap - EXIT
  if [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; then note "cleanup: stopping the launch"; bounded 120 "$L" stop >> "$S/stop-cleanup.out" 2>&1; wait "$SERVE_PID"; fi
  if [ "$CACHE_ASIDE" = 1 ]; then
    eval "$RESTORE"; local a=$?; $SSH "$RESTORE"; note "cleanup: standing prefix cache back, the session's parked as $PARKED, on both Macs (rc this=$a other=$?)"
  fi
  exit "$code"
}
[ $DRY = 1 ] || { trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP; }
# aside: the standing cache out of the way on both Macs (a resume then takes the session's parked cache back)
aside() {
  x 'CACHE_ASIDE=1; eval "$ASIDE" && $SSH "$ASIDE" || { note "could not move the standing prefix cache aside; stopping"; exit 1; }; note "standing prefix cache moved aside on both Macs"'
}

step prerequisites
if [ -z "${TB:-}" ]; then
  x "TB=\$(cargo test -p leo-rank --test prefix_e2e --no-run --message-format=json 2>/dev/null | jq -r 'select(.executable != null and .target.name == \"prefix_e2e\") | .executable' | tail -1)"
fi
x "[ -x \"\$TB\" ] || { note \"no prefix_e2e test binary (\$TB)\"; exit 1; }"
x "note \"TB=\$TB\""
x 'tools/link-aliases.sh "$PWD/target/release" || { note "target/release has no usable leo (cargo build --release -p leo)"; exit 1; }'
x '[ -L "$L" ] && [ "$(readlink "$L")" = leo ] || { note "$L is not an alias symlink to leo (an install from before the multicall executable): run the first migration first (tools/install.sh, then leoctl sync in an acquire; docs/ops.md section 2)"; exit 1; }'
check_service() {
  x '"$L" status --json > "$S/status-$A.jsonl" && jq -e '\''select(.schema == 1 and .event == "status") | .service == null'\'' "$S/status-$A.jsonl" >/dev/null || { note "could not confirm :18080 is free of a cooperative service; stopping"; exit 1; }'
}

if [ -n "$RESUME" ]; then
step "resume-on2-sync $A"
x 'cp "$STATE/install.txt" "$S/install-before-resume-$A.txt"'
x 'bounded 600 env PATH="$PWD/target/release:$PATH" "$L" sync > "$S/sync-resume-$A.log" 2>&1; r=$?; rc $r'
x 'cp "$STATE/install.txt" "$S/install-after-resume-$A.txt"'
x '[ $r -eq 0 ] || { note "sync failed; stopping"; exit 1; }'
check_service
step "resume-on2-cache $A"
# the standing cache aside again, and the session's parked cache back in its place
aside
x 'eval "$UNPARK" && $SSH "$UNPARK"; rc $?; [ -e "$(eval echo "$TARGET")" ] || note "no parked session cache on this Mac ($PARKED): every on2 block will miss"'
# the build id is the sha of the synced leo (leo-rank in a record of the separate binaries): another build would miss
# every block the session stored
x 'cmp -s <(grep -E "^file leo(-rank)? " "$S/install-after.txt") <(grep -E "^file leo(-rank)? " "$STATE/install.txt") || { note "the installed leo is not the session build (another build id: every SSD block would miss); stopping"; exit 1; }; note "leo is the session build: $(grep -E "^file leo(-rank)? " "$S/install-after.txt")"'
x 'git -C "$WS" rev-parse HEAD > "$S/git-rev-resume-$A.txt"; git -C "$WS" status --short >> "$S/git-rev-resume-$A.txt"'
x '{ echo "## lock host"; df -h ~; echo "## other host"; $SSH '\''df -h ~'\''; } > "$S/df-resume-$A.txt" 2>&1; cat "$S/df-resume-$A.txt" >> "$S/steps.txt"'
x '{ $L status; vm_stat; } > "$S/status-before-resume-$A.txt" 2>&1'

step "resume-on2-archive $A"
# the earlier on2 attempt: its files, client.jsonl lines and runs.txt lines move to on2-attempt-<stamp>/
x 'O="$S/on2-attempt-$A"; mkdir -p "$O"; for f in serve-on2.jsonl serve-on2.out stop-on2.out client-on2.out status-on2.jsonl status-on2.txt stats-on2-rank0.json stats-on2-rank1.json summary.md report.out; do [ -e "$S/$f" ] && mv "$S/$f" "$O/"; done; true'
x 'jq -c "select(.phase == \"on2\")" "$S/client.jsonl" > "$O/client-on2.jsonl" && jq -c "select(.phase != \"on2\")" "$S/client.jsonl" > "$S/client.jsonl.new" && mv "$S/client.jsonl.new" "$S/client.jsonl"; rc $?'
x 'grep -E "^(ready_)?on2=" "$S/runs.txt" > "$O/runs-on2.txt"; grep -vE "^(ready_)?on2=" "$S/runs.txt" > "$S/runs.txt.new"; mv "$S/runs.txt.new" "$S/runs.txt"; note "the earlier on2 attempt: $O ($(grep -c . "$O/client-on2.jsonl") client lines)"'

step "resume-on2-corrupt-check $A"
x 'python3 tools/prefix-cache-report.py ensure-corrupt 1 $(jq -r .path "$S/blocks-c-rank1.jsonl") > "$S/corrupt-resume-$A.txt" 2>&1; r=$?; rc $r; cat "$S/corrupt-resume-$A.txt" | tee -a "$S/corrupt.txt" >> "$S/steps.txt"; [ $r -eq 0 ] || { note "no single C block 1 file on rank 1; stopping"; exit 1; }'
else
step sync
x 'cp "$STATE/install.txt" "$S/install-before.txt"'
x 'bounded 600 env PATH="$PWD/target/release:$PATH" "$L" sync > "$S/sync.log" 2>&1; r=$?; rc $r'
x 'cp "$STATE/install.txt" "$S/install-after.txt"'
x '[ $r -eq 0 ] || { note "sync failed; stopping"; exit 1; }'
check_service
x 'git -C "$WS" rev-parse HEAD > "$S/git-rev.txt"; git -C "$WS" status --short >> "$S/git-rev.txt"'
x '{ echo "## lock host"; df -h ~; echo "## other host"; $SSH '\''df -h ~'\''; } > "$S/df.txt" 2>&1; cat "$S/df.txt" >> "$S/steps.txt"'
x '{ $L status; vm_stat; } > "$S/status-before.txt" 2>&1'
x 'a=$(python3 tools/prefix-cache-report.py clock); h=$($SSH '\''python3 - clock'\'' < tools/prefix-cache-report.py); b=$(python3 tools/prefix-cache-report.py clock); echo "hi_offset_ms=$(echo "$h - ($a + $b) / 2" | bc)" > "$S/clock.txt"; cat "$S/clock.txt" >> "$S/steps.txt"'
x 'note "iogpu.disable_wired_collector lo=$(sysctl -n iogpu.disable_wired_collector) hi=$($SSH '\''sysctl -n iogpu.disable_wired_collector'\'') (want 1)"'

step cache-aside
x "{ ls -la $CACHE/$LGLOB; $SSH 'ls -la $CACHE/$LGLOB'; } > \"\$S/cache-before.txt\" 2>&1"
aside
fi

# serve <phase> <leo-rank args>: leoctl serve in the background, timed to the first 200 on /v1/models
serve() {
  local phase=$1 args="$(text_only_args "$PWD/target/release") $2"
  step "serve-$phase"
  x "t0=\$(now); \$L serve --json --label prefix-$phase -- $args > \"\$S/serve-$phase.jsonl\" 2> \"\$S/serve-$phase.out\" & SERVE_PID=\$!"
  x "ok=no; for _ in \$(seq 1 1200); do curl -sf -m 1 $URL/v1/models > /dev/null 2>&1 && { ok=yes; break; }; kill -0 \$SERVE_PID 2>/dev/null || break; sleep 0.05; done"
  x "note \"ready_$phase=\$(echo \"\$(now) - \$t0\" | bc) (ready=\$ok)\"; echo \"ready_$phase=\$(echo \"\$(now) - \$t0\" | bc)\" >> \"\$S/runs.txt\""
  x "for _ in \$(seq 1 100); do [ -n \"\$(ev \"\$S/serve-$phase.jsonl\" ready)\" ] && break; kill -0 \"\$SERVE_PID\" 2>/dev/null || break; sleep 0.1; done"
  x "[ -n \"\$(ev \"\$S/serve-$phase.jsonl\" ready)\" ] || { note 'serve-$phase did not emit a ready event; stopping'; bounded 120 \"\$L\" stop >> \"\$S/stop-$phase.out\" 2>&1; exit 1; }"
}
# client <phase> <cases>
client() {
  step "client-$1 $2"
  x "PREFIX_PHASE=$1 PREFIX_CASES=$2 PREFIX_OUT=\"\$S/client.jsonl\" PREFIX_W_TOKENS=$W_TOKENS LEO_E2E_URL=$URL bounded 600 \"\$TB\" --ignored --exact prefix_cases --nocapture --test-threads=1 >> \"\$S/client-$1.out\" 2>&1; rc \$?"
}
status() {
  x "{ \$L status --json > \"\$S/status-$1.jsonl\"; vm_stat; } > \"\$S/status-$1.txt\" 2>&1; jq -c '.prefix[]' \"\$S/status-$1.jsonl\" | tee -a \"\$S/steps.txt\""
}
# finish <phase>: leoctl stop (the cache flushes), wait for serve, the run dir, both Macs' stats.json
finish() {
  local phase=$1
  step "stop-$phase"
  x "bounded 120 \"\$L\" stop >> \"\$S/stop-$phase.out\" 2>&1; rc \$?; wait \$SERVE_PID; note \"serve-$phase exit=\$?\""
  x "d=\$(ev \"\$S/serve-$phase.jsonl\" ready | jq -er '.run_dir | strings | select(length > 0)') || { note 'serve-$phase ready event has no run directory; stopping'; exit 1; }; echo \"$phase=\$d\" >> \"\$S/runs.txt\"; note \"$phase=\$d\""
  x "perl -pe 's/\\e\\[[0-9;]*m//g' \"\$d\"/rank*/log | grep -E 'prefix cache (on|off|flushed|flush hit)|stop signal' | tee -a \"\$S/steps.txt\""
  x "cat $CACHE/$LGLOB/rank1/stats.json > \"\$S/stats-$phase-rank1.json\" 2>/dev/null; \$SSH 'cat $CACHE/$LGLOB/rank0/stats.json' > \"\$S/stats-$phase-rank0.json\" 2>/dev/null; true"
}

if [ -z "$RESUME" ]; then
serve off "$OFF"
client off P1,P2,P3,P4,T1,T2,S,sampled,C,Y0
finish off

serve on1 "$ON"
client on1 C
step blocks-c
# the cache was cleared, so rank 1's block files are C's two once its writes land (bounded wait)
x 'for _ in $(seq 1 100); do [ "$(python3 tools/prefix-cache-report.py blocks | wc -l)" -ge 2 ] && break; sleep 0.1; done; python3 tools/prefix-cache-report.py blocks > "$S/blocks-c-rank1.jsonl"; note "C block files on rank 1: $(wc -l < "$S/blocks-c-rank1.jsonl")"'
client on1 P1,P2,T1,T2,S,sampled
status on1
x 'sleep 3'   # Y0's baseline: no SSD write queued (the report checks Y0's `pending`)
client on1 Y0
step watch-wy
# each watcher ends itself when <data>/prefix-watch-$A.stop appears on its Mac (it deletes that file), or after
# 300 s; WL and WH are this shell's own children (the local python, the local ssh client), waited for, never killed
x 'python3 tools/prefix-cache-report.py watch 300 prefix-watch-$A > "$S/watch-wy-rank1.jsonl" 2>&1 & WL=$!; $SSH "${LENV}python3 - watch 300 prefix-watch-$A" < tools/prefix-cache-report.py > "$S/watch-wy-rank0.jsonl" 2>&1 & WH=$!'
client on1 WY
x 'sleep 2; touch "$DATA/prefix-watch-$A.stop"; $SSH "touch \${XDG_DATA_HOME:-\$HOME/.local/share}/leo/prefix-watch-$A.stop"; wait $WL $WH; note "block files seen during WY: lo $(grep -c "\"initial\": false" "$S/watch-wy-rank1.jsonl") hi $(grep -c "\"initial\": false" "$S/watch-wy-rank0.jsonl")"'
status on1-end
finish on1
step corrupt
x 'python3 tools/prefix-cache-report.py corrupt 1 $(jq -r .path "$S/blocks-c-rank1.jsonl") > "$S/corrupt.txt" 2>&1; rc $?; cat "$S/corrupt.txt" >> "$S/steps.txt"'
fi

serve on2 "$ON"
client on2 P3,T2,C,P4
status on2
finish on2

step report
x '{ $L status; vm_stat; } > "$S/status-after.txt" 2>&1'
x 'python3 tools/prefix-cache-report.py "$S" > "$S/report.out" 2>&1; rc $?; cat "$S/report.out"'
x 'note "session $S done"'
