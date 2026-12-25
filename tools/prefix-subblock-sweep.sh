#!/bin/bash
# Sub-block prefix-reuse sweep: ONE `leoctl acquire` session on the lock host. Phases (ARMS, default exact,new,cold,base):
#   exact  the exactness probe (`probe prefill --parts replay`, both ranks, real TP) of the new build on the off-grid cohort
#          (G2 mechanism, G3 rounding-only chunking, G4 policy, rank identity) and on the on-grid control cohort, then the
#          control on the base build (G1: on-grid records equal between the builds): tools/prefix-subblock-probe-report.py;
#   new    this change served with the default 4 GiB memory + 64 GiB SSD prefix cache, the scripted thinking-mode
#          workloads (tools/prefix-subblock-workloads.py), the interference case;
#   cold   the new build with the cache off: the first COLD_TURNS turns of every session (TTFT and text reference);
#   base   the build from main's base commit, same flags as new;
#   ab     (optional, AB_WT set) a paired served A/B of an alternate build, below.
# The phases run in the order exact(new), new, cold, exact(base), base, ab, so the builds change as few times as the
# order allows and the base build is installed at the end (the last sync of a session). Every
# sync and launch runs under the session's one lease, attached to the same resident segment, so each worktree's build
# must be one that knows leases.
#
# Before the session (no hardware, one command each):
#   python3 tools/prefix-subblock-workloads.py gen $WL --long        # --long adds the 190K session (about 90 s cold)
#   PREFIX_REUSE_WORKLOADS=$WL PREFIX_REUSE_OUT=$WL cargo test -p leo-rank --test prefix_reuse -- --ignored --nocapture
#                                                                    # the offline reference ($WL/reference.jsonl)
#   uv run --with tokenizers tools/prefix-subblock-cohort.py <PG-19 test books dir> $COH     # the replay cohorts
#   cargo build --release -p leo   in BOTH worktrees (the new one and a checkout of main's base commit; and AB_WT's)
# Run (outside the quiet hours: `leoctl quiet status` is recorded before and after in the session dir):
#   leoctl acquire --hosts all --timed exclusive --shm attach --timeout 900 --duration 14400 -- \
#     env WL=$WL COH=$COH bash tools/prefix-subblock-sweep.sh <new worktree> <base worktree> <alias>
#   bash tools/prefix-subblock-sweep.sh --dry-run <new worktree> <base worktree> <alias>     # prints every command, runs nothing
# A cooperative `leoctl serve` may stay registered (its front keeps :18080): the session serves on PORT (default 18090, set in
# leo.toml for the session; leo.toml is restored and synced with the installed build at exit, also after an abort).
# Environment: PORT, WL (default $STATE/prefix-subblock-wl), COH (default $STATE/prefix-subblock-cohort; the same absolute path is
# made on the other host), ARMS, COLD_TURNS (3), NAMES (the workloads, default w1a,w1a_rc,w1b,w1c,w2,w3a,w3b,w4; w1b190 is
# added when its file exists), AB_WT, AB_ROUNDS (3).
# Duration [est.]: exact about 40 min (96 + 2 x 64 probe cases), new/base about 40 min each, cold about 15 min, ab 3 rounds x
# 2 launches (a launch to ready takes minutes), so 3.5-4 h; a shorter acquire needs a narrower ARMS or NAMES.
#
# ab (optional, the alternate build, e.g. the Engram reader-thread read): AB_WT is a worktree with target/release/leo. Every
# round launches the new build (A) and the alternate (B) one after the other, alternating which goes first, cache off, runs
# a 64-token warm-up stream (phase ab-warm, ignored by the comparison) and then the same 8 requests (the first of w3a and
# w4, thinking mode, T 1.0, top_p 0.95 as the server forces, fixed seeds): AB_ROUNDS rounds give 24 requests an arm. The
# report pairs them by request and round.
#
# The standing service's prefix cache is kept: before anything runs, the session moves <data>/prefix-cache aside on both
# Macs (to prefix-cache.standing-<session>), and at its end (also an abort or a signal) deletes its own cache and moves the
# standing one back. Without this, the session's builds would delete the standing build's files (another build id).
# Per serving arm: sync the build; clear the session's prefix cache on both Macs; serve; run each workload (one client.jsonl line per
# request: phase = the arm); `leoctl status` and stats.json after each workload; the interference case on the cache arms
# (the beside-stream alone, then beside w5's turns 1 and 2 with max_tokens 8); stop. Then tools/prefix-subblock-report.py.
# The regression gate, B=1 and served==bench are the change's other gates and are run by their own commands (docs/ops.md).
# Outputs in $STATE/runs/<stamp>-prefix-subblock-sweep/: steps.txt, client.jsonl, reference.jsonl (copied), runs.txt,
# probe-*.jsonl (both ranks' records), probe-offgrid.out, probe-grid.out, status-<arm>-<workload>.txt,
# stats-<arm>-rank<r>.json, quiet-before.txt, quiet-after.txt, summary.md, per-launch run dirs.
set -u
DRY=0
[ "${1-}" = --dry-run ] && { DRY=1; shift; }
WSN=${1:?usage: $0 [--dry-run] <new worktree> <base worktree> <ssh alias of the other host>}
WSB=${2:?usage: $0 [--dry-run] <new worktree> <base worktree> <ssh alias of the other host>}
REMOTE=${3:?usage: $0 [--dry-run] <new worktree> <base worktree> <ssh alias of the other host>}
L=$(command -v leoctl) || { echo 'no leoctl on PATH (tools/install.sh)' >&2; exit 1; }
STATE=$(case "${XDG_STATE_HOME-}" in (/*) printf %s "$XDG_STATE_HOME";; (*) printf %s "$HOME/.local/state";; esac)/leo
DATA=$(case "${XDG_DATA_HOME-}" in (/*) printf %s "$XDG_DATA_HOME";; (*) printf %s "$HOME/.local/share";; esac)/leo
WL=${WL:-$STATE/prefix-subblock-wl}
ARMS=${ARMS:-exact,new,cold,base}
COLD_TURNS=${COLD_TURNS:-3}
COH=${COH:-$STATE/prefix-subblock-cohort}
AB_WT=${AB_WT:-}
AB_ROUNDS=${AB_ROUNDS:-3}
NAMES=${NAMES:-w1a,w1a_rc,w1b,w1c,w2,w3a,w3b,w4}
PORT=${PORT:-18090}   # the session's HTTP port, set in leo.toml for the session (a cooperative service keeps :18080 with its front)
URL=http://127.0.0.1:$PORT
CONF=${LEO_CONFIG:-$(case "${XDG_CONFIG_HOME-}" in (/*) printf %s "$XDG_CONFIG_HOME";; (*) printf %s "$HOME/.config";; esac)/leo/leo.toml}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=5 $REMOTE"
# shellcheck source=tools/text-only-args.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/text-only-args.sh"
# shellcheck source=tools/session-lease.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/session-lease.sh"
ON="--prefix-mem-gib 4 --prefix-ssd-gib 64"
OFF="--prefix-mem-gib 0 --prefix-ssd-gib 0"
CACHE='${XDG_DATA_HOME:-${HOME:?}/.local/share}/leo/prefix-cache'   # expanded by each Mac's own shell
S=$STATE/runs/$(date -u +%Y%m%dT%H%M%SZ)-prefix-subblock-sweep

if [ $DRY = 1 ]; then
  echo "# dry run: every command of the live session, in order (nothing runs), with"
  echo "# WSN=$WSN WSB=$WSB L=$L SSH='$SSH' S=$S WL=$WL ARMS=$ARMS COLD_TURNS=$COLD_TURNS NAMES=$NAMES"
  echo "# first: $L --json lease verify   # the attach lease (tools/session-lease.sh), kept in $S/lease.jsonl"
else
  LEASE=$(session_lease "$L" "--timeout 900 --duration 14400 -- env WL=$WL COH=$COH bash $0 $WSN $WSB $REMOTE") || exit 2
  [ -r "$WL/reference.jsonl" ] || { echo "no $WL/reference.jsonl: run the offline analysis first (see the header)" >&2; exit 2; }
  mkdir -p "$S"
  printf '%s\n' "$LEASE" > "$S/lease.jsonl"
fi

x() { if [ $DRY = 1 ]; then printf '%s\n' "$1"; else eval "$1"; fi; }
step() { if [ $DRY = 1 ]; then echo; echo "## $1"; else echo "== $1 $(date -u +%FT%TZ)" | tee -a "$S/steps.txt"; fi; }
rc() { [ $DRY = 1 ] || echo "rc=$1" | tee -a "$S/steps.txt"; }
note() { [ $DRY = 1 ] || echo "$*" | tee -a "$S/steps.txt"; }
ev() { [ -r "$1" ] || return 0; jq -Rc --arg e "$2" 'fromjson? | select(type == "object" and .schema == 1 and .event == $e)' "$1" | tail -1; }
bounded() { local s=$1; shift; perl -e 'alarm shift; exec @ARGV or die "exec: $!"' "$s" "$@"; }
has() { case ",$ARMS," in (*",$1,"*) return 0;; esac; return 1; }

STANDING="$CACHE.standing-$(basename "$S")"
# ASIDE / RESTORE: the standing cache out of the session's way and back (each Mac's shell; no single quotes, for ssh).
# RESTORE deletes only a cache it replaces with the standing one, so a Mac where the move aside failed keeps its cache.
ASIDE="if [ -e $CACHE ] && [ ! -e $STANDING ]; then mv $CACHE $STANDING; fi"
RESTORE="if [ -e $STANDING ]; then rm -rf $CACHE && mv $STANDING $CACHE; fi"
SERVE_PID= CONF_CHANGED=0 CACHE_ASIDE=0
# the end of the session (also an abort): stop a launch still running, restore leo.toml and sync it with the installed build
cleanup() {
  local code=$?
  trap - EXIT
  if [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; then note "cleanup: stopping the launch"; bounded 120 "$L" stop >> "$S/stop-cleanup.out" 2>&1; fi
  if [ "$CACHE_ASIDE" = 1 ]; then
    eval "$RESTORE"; local a=$?; $SSH "$RESTORE"; note "cleanup: the standing prefix cache is back on both Macs (rc this=$a other=$?)"
  fi
  if [ "$CONF_CHANGED" = 1 ]; then
    cp "$S/leo.toml.before" "$CONF" && note "cleanup: leo.toml restored"
    bounded 600 "$L" sync > "$S/sync-restore.log" 2>&1; note "cleanup: sync of the installed build and the restored config rc=$?"
  fi
  note "exit=$code session=$S"
  exit "$code"
}
[ $DRY = 1 ] || { trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP; }

step prerequisites
x '[ -x "$WSN/target/release/leo" ] && [ -x "$WSB/target/release/leo" ] || { note "both worktrees need target/release/leo (cargo build --release -p leo)"; exit 1; }'
x '[ -L "$L" ] && [ "$(readlink "$L")" = leo ] || { note "$L is not an alias symlink to leo: see docs/ops.md section 2"; exit 1; }'
x 'for w in "$WSN" "$WSB" ${AB_WT:+"$AB_WT"}; do tools/link-aliases.sh "$w/target/release" && lease_build "$w/target/release" || { note "no build in $w that can run under this lease"; exit 1; }; done'
x '"$L" status --json > "$S/status-start.jsonl"; note "service: $(jq -c '\''select(.schema == 1 and .event == "status") | .service.state'\'' "$S/status-start.jsonl")"'
x 'for h in this other; do if [ $h = this ]; then o=$(lsof -nP -iTCP:$PORT -sTCP:LISTEN 2>/dev/null); else o=$($SSH "lsof -nP -iTCP:$PORT -sTCP:LISTEN" 2>/dev/null); fi; [ -z "$o" ] || { note "port $PORT is in use on the $h host: $o"; exit 1; }; done'
x 'cp "$CONF" "$S/leo.toml.before" && CONF_CHANGED=1 && python3 tools/concurrency-report.py set-http-port "$CONF" "$PORT" && diff "$S/leo.toml.before" "$CONF" | tee -a "$S/steps.txt"'
x 'CACHE_ASIDE=1; eval "$ASIDE" && $SSH "$ASIDE" || { note "could not move the standing prefix cache aside; stopping"; exit 1; }; note "standing prefix cache moved aside on both Macs"'
x 'cp "$WL/reference.jsonl" "$S/reference.jsonl"; cp "$WL/manifest.json" "$S/" 2>/dev/null; { $L quiet status; vm_stat; } > "$S/quiet-before.txt" 2>&1'
x 'for w in w1b190; do [ -r "$WL/$w.jsonl" ] && NAMES="$NAMES,$w"; done; true'
x '{ git -C "$WSN" rev-parse HEAD; git -C "$WSN" status --short; git -C "$WSB" rev-parse HEAD; } > "$S/git-rev.txt"'

# arm_sync <worktree> <label>: sync that build, once per change of build
LAST=
arm_sync() {
  [ "$LAST" = "$1" ] && return 0
  step "sync-$2"
  x "tools/link-aliases.sh \"$1/target/release\" || { note 'no usable leo in $1/target/release'; exit 1; }"
  x "cp \"\$STATE/install.txt\" \"\$S/install-before-$2.txt\" 2>/dev/null; bounded 600 env PATH=\"$1/target/release:\$PATH\" \"\$L\" sync > \"\$S/sync-$2.log\" 2>&1; r=\$?; rc \$r; cp \"\$STATE/install.txt\" \"\$S/install-after-$2.txt\"; [ \$r -eq 0 ] || { note 'sync failed; stopping'; exit 1; }"
  LAST=$1
}
serve() {
  # LAST is the worktree whose build the last sync installed; an older base build predates the flag and is text-only.
  local arm=$1 args="$(text_only_args "${LAST:+$LAST/target/release}") $2"
  step "serve-$arm"
  x "\$L serve --json --label prefix-subblock-$arm -- $args > \"\$S/serve-$arm.jsonl\" 2> \"\$S/serve-$arm.out\" & SERVE_PID=\$!"
  x "for _ in \$(seq 1 1200); do curl -sf -m 1 $URL/v1/models > /dev/null 2>&1 && break; kill -0 \$SERVE_PID 2>/dev/null || break; sleep 0.1; done"
  x "for _ in \$(seq 1 100); do [ -n \"\$(ev \"\$S/serve-$arm.jsonl\" ready)\" ] && break; kill -0 \"\$SERVE_PID\" 2>/dev/null || break; sleep 0.1; done"
  x "[ -n \"\$(ev \"\$S/serve-$arm.jsonl\" ready)\" ] || { note 'serve-$arm did not emit a ready event; stopping'; bounded 120 \"\$L\" stop >> \"\$S/stop-$arm.out\" 2>&1; exit 1; }"
}
# client <arm> <workloads> [extra args]
client() {
  local arm=$1 names=$2; shift 2
  step "client-$arm $names $*"
  x "bounded 3600 python3 tools/prefix-subblock-client.py run --workloads \"\$WL\" --names $names --phase $arm --out \"\$S/client.jsonl\" --url $URL $* >> \"\$S/client-$arm.out\" 2>&1; rc \$?"
}
status() {
  x "{ \$L status --json | jq -c '.prefix[]?'; vm_stat; } > \"\$S/status-$1-$2.txt\" 2>&1; head -3 \"\$S/status-$1-$2.txt\" >> \"\$S/steps.txt\""
}
finish() {
  local arm=$1
  step "stop-$arm"
  x "bounded 120 \"\$L\" stop >> \"\$S/stop-$arm.out\" 2>&1; rc \$?; wait \$SERVE_PID; note \"serve-$arm exit=\$?\""
  x "d=\$(ev \"\$S/serve-$arm.jsonl\" ready | jq -er '.run_dir | strings | select(length > 0)') || { note 'serve-$arm ready event has no run directory'; exit 1; }; echo \"$arm=\$d\" >> \"\$S/runs.txt\"; note \"$arm=\$d\""
  x "cat $CACHE/*/rank1/stats.json > \"\$S/stats-$arm-rank1.json\" 2>/dev/null; $SSH 'cat $CACHE/*/rank0/stats.json' > \"\$S/stats-$arm-rank0.json\" 2>/dev/null; true"
}
clear_cache() {
  step "clear-cache-$1"
  # the session's own cache (the standing one is aside)
  x "rm -rf $CACHE; $SSH 'rm -rf $CACHE'; rc \$?"
}
# the interference case: the beside-stream alone, then beside w5's two turns (the second one hits and inserts a tail)
interference() {
  local arm=$1
  step "interference-$arm"
  x "bounded 600 python3 tools/prefix-subblock-client.py decode --out \"\$S/client.jsonl\" --phase $arm --tag alone --tokens 400 --url $URL >> \"\$S/client-$arm.out\" 2>&1; rc \$?"
  for t in 1 2; do
    x "( bounded 600 python3 tools/prefix-subblock-client.py decode --out \"\$S/client.jsonl\" --phase $arm --tag w5-turn$t --tokens 400 --url $URL >> \"\$S/client-$arm.out\" 2>&1 ) & YP=\$!; sleep 1"
    client "$arm" w5 --turn $t --max-tokens 8
    x 'wait $YP'
  done
}

run_arm() {
  local arm=$1 wt=$2 args=$3 extra=$4
  has "$arm" || return 0
  arm_sync "$wt" "$arm"
  clear_cache "$arm"
  serve "$arm" "$args"
  if [ "$arm" = cold ]; then
    client "$arm" "$NAMES,w5" --first "$COLD_TURNS"
  else
    for w in ${NAMES//,/ }; do
      client "$arm" "$w"
      status "$arm" "$w"
    done
    interference "$arm"
  fi
  finish "$arm"
}
# probe <label> <cohort file> <replay max tokens>: `probe prefill --parts replay` on both ranks (the cohort file is on both Macs
# at the same path), then both ranks' records into $S/probe-<label>-rank<r>.jsonl
probe() {
  local label=$1 file=$2 mt=$3
  step "probe-$label"
  x "bounded 3600 \"\$L\" run --json --label prefix-subblock-$label -- probe prefill --parts replay --collective tp --replay-jsonl \"\$COH/$file\" --replay-max-tokens $mt > \"\$S/probe-$label.events\" 2> \"\$S/probe-$label.out\"; rc \$?"
  x "d=\$(jq -er 'select(.event == \"started\" or .event == \"ready\") | .run_dir' \"\$S/probe-$label.events\" | head -1) || { note 'probe-$label has no run directory'; return 1; }; echo \"probe-$label=\$d\" >> \"\$S/runs.txt\"; cp \"\$d/rank1/probe-prefill.jsonl\" \"\$S/probe-$label-rank1.jsonl\""
  x "rd=\$(basename \"\$d\"); $SSH 'cat \"\${XDG_STATE_HOME:-\$HOME/.local/state}/leo/runs/'\$rd'/rank0/probe-prefill.jsonl\"' > \"\$S/probe-$label-rank0.jsonl\"; rc \$?"
}
# exact_new: the exactness cohorts on the new build; exact_base: the on-grid control on the base build, then the reports
exact_new() {
  has exact || return 0
  arm_sync "$WSN" new
  step cohorts
  x 'for f in cohort-offgrid.jsonl cohort-grid.jsonl; do [ -r "$COH/$f" ] || { note "no $COH/$f (tools/prefix-subblock-cohort.py)"; exit 1; }; done'
  x '$SSH "mkdir -p \"$COH\"" && scp -q -o BatchMode=yes "$COH"/cohort-*.jsonl "$REMOTE:$COH/"; rc $?'
  probe offgrid-new cohort-offgrid.jsonl 128
  probe grid-new cohort-grid.jsonl 32
  x 'python3 tools/prefix-subblock-probe-report.py offgrid "$COH/cohort-offgrid.jsonl" "$S/probe-offgrid-new-rank0.jsonl" "$S/probe-offgrid-new-rank1.jsonl" > "$S/probe-offgrid.out" 2>&1; rc $?; cat "$S/probe-offgrid.out"'
}
exact_base() {
  has exact || return 0
  arm_sync "$WSB" base
  probe grid-base cohort-grid.jsonl 32
  x 'python3 tools/prefix-subblock-probe-report.py grid "$S/probe-grid-base-rank0.jsonl" "$S/probe-grid-base-rank1.jsonl" "$S/probe-grid-new-rank0.jsonl" "$S/probe-grid-new-rank1.jsonl" > "$S/probe-grid.out" 2>&1; rc $?; cat "$S/probe-grid.out"'
}
# ab: a paired served A/B of an alternate build (AB_WT: a worktree with target/release/leo) against the new build, cache off,
# thinking mode (T 1.0, top_p 0.95 as the server forces), the same 8 requests (the first of w3a, w4) in AB_ROUNDS rounds
# (default 3: 24 requests an arm); every round launches both builds, alternating which goes first; each launch first runs a
# warm-up stream that is not recorded in a comparison (phase ab-warm). One runtime launch at a time, so the builds take turns.
ab() {
  has ab || return 0
  [ -n "$AB_WT" ] || { note 'ARMS has ab but AB_WT is not set'; exit 1; }
  local r first second
  for r in $(seq 1 "$AB_ROUNDS"); do
    if [ $((r % 2)) = 1 ]; then first=A second=B; else first=B second=A; fi
    for side in $first $second; do
      if [ $side = A ]; then wt=$WSN; else wt=$AB_WT; fi
      arm_sync "$wt" "ab-$side"
      serve "ab-$side-r$r" "$OFF"
      x "bounded 600 python3 tools/prefix-subblock-client.py decode --out \"\$S/client.jsonl\" --phase ab-warm --tag $side-r$r --tokens 64 --url $URL >> \"\$S/client-ab.out\" 2>&1"
      client "ab-$side-r$r" w3a,w4 --limit 8
      finish "ab-$side-r$r"
    done
  done
}

exact_new
run_arm new "$WSN" "$ON" ""
run_arm cold "$WSN" "$OFF" ""
exact_base
run_arm base "$WSB" "$ON" ""
ab
# leave the base build installed (the base arm's, when it ran)
has ab && arm_sync "$WSB" restore

step report
x '{ $L quiet status; $L status; vm_stat; } > "$S/quiet-after.txt" 2>&1'
x 'python3 tools/prefix-subblock-report.py "$S" > "$S/report.out" 2>&1; rc $?; cat "$S/report.out"'
x 'note "session $S done"'
