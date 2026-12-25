#!/bin/bash
# A short regression gate for work on image input (vision): much faster than tools/check.sh, and NOT a replacement for it:
# run tools/check.sh before every merge. Run this one on the build host while developing.
#   tools/check-vision.sh
# Stages, in order; the first failure stops the gate with a nonzero exit (a later stage never masks it), and the end of
# the output (also after a failure) lists each stage's seconds:
# 1. cargo fmt --all --check
# 2. cargo clippy --workspace --all-targets --locked -- -D warnings
# 3. nextest and doctests for the CPU crates a vision change touches: leo-server (HTTP API and request parsing),
#    leo-engine (scheduling and the prefix cache), leo-shm (the HF snapshot conversion, which drops the `vision.*`
#    tensors today). All three are in tools/check-run.sh's `cpu` list, so they need no GPU and no GPU lock; their tests
#    use temp locks and fake ranks.
# 4. `cargo test --no-run` builds every test executable of the workspace except those three crates and cargo's JSON
#    lists them (the discovery). Then:
#    a. leo-weights (a GPU crate: the weight loader and shm tests, which must keep passing as vision weights are added):
#       every one of its test targets runs whole through tools/gpu-test.sh, in its own stage.
#    b. leo-rank's `codec` test target (the tokenizer and the streaming detokenizer) runs whole through
#       tools/gpu-test.sh, named here since nothing in it is named for vision.
#    c. the vision tests of every other crate, GPU ones included: a test target whose name contains the word `vision`
#       (tests/vision.rs) runs whole; in any other target each executable's own `--list` is searched for test names
#       containing the word `vision` (not `revision`) and exactly those cases run (libtest `--exact NAME...`, which
#       gpu-test.sh passes through: `-- --exact NAME...`). A crate of check-run.sh's `cpu` list (leo, leoctl, leo-check,
#       leo-lock, leo-obs, leo-paths, leo-quiet; no GPU) runs plain `cargo test --locked -p P`; any other (leo-model,
#       leo-rank, leo-mlx, leo-tp, ...) runs through tools/gpu-test.sh, the focused GPU runner. No match anywhere
#       prints one line saying so and passes (no vision tests exist yet).
#    A failing build, listing or test fails the gate; so does a match in a binary target, which gpu-test.sh cannot
#    select (it has no --lib or --test form). The full GPU group is not run.
# Not run, against the full check: the tools' Python tests, the production feature gate and leoctl unit test stage,
# the other GPU tests, the two-host group, check-long and the regression gate.
#
# Hold check.lock for the whole gate as in tools/check.sh (busy: exit 75, or queue with LEO_CHECK_WAIT=1).
# Hold timed.lock shared for each Cargo and --list command; their stage times include any wait for a timed run.
# The focused runner protects its own preparation. Never keep a shared hold around it: an older all-host
# timed-exclusive request could wait for that hold while the focused request waits behind it in the queue,
# even with --timed none. Under a lease, the timed wrapper and the focused runner verify it before nesting.
set -euo pipefail
cd "$(dirname "$0")/.."
state="$(case "${XDG_STATE_HOME-}" in (/*) printf %s "$XDG_STATE_HOME";; (*) printf %s "$HOME/.local/state";; esac)/leo"

if [ "${1-}" != --inner ]; then
  [ "$#" -eq 0 ] || { echo "usage: tools/check-vision.sh" >&2; exit 2; }
  mkdir -p "$state"
  exec perl tools/check-lock.pl "$state/check.lock" bash tools/check-vision.sh --inner
fi

perl tools/check-lock.pl --verify "$state/check.lock"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}"
timed=(perl "$PWD/tools/timed-lock.pl" "$state/timed.lock")

# The CPU crates of stage 3 and, with them, the rest of tools/check-run.sh's `cpu` list (no GPU: plain cargo test).
vision_cpu=(leo-engine leo-server leo-shm)
other_cpu=(leo leoctl leo-check leo-lock leo-obs leo-paths leo-quiet)

work=$(mktemp -d)
queued=${LEO_CHECK_LOCK_WAIT:-0}
summary=()
if [ "$queued" -gt 0 ]; then summary+=("wait for another full check: $queued s"); fi

report() {
  printf 'check-vision timing:\n' >&2
  printf '  %s\n' "${summary[@]}" >&2
}
cleanup() {
  local rc=$?
  report || true
  rm -rf "$work"
  return "$rc"
}
trap cleanup EXIT
trap "exit 143" INT TERM

# stage NAME CMD...: runs CMD, records its seconds in the summary, returns its status.
stage() {
  local name=$1 s=$SECONDS rc=0
  shift
  "$@" || rc=$?
  if [ "$rc" -eq 0 ]; then summary+=("$name: $((SECONDS - s)) s"); else summary+=("$name: $((SECONDS - s)) s (exit $rc)"); fi
  return "$rc"
}

in_list() {
  local x=$1 e
  shift
  for e in "$@"; do [ "$e" = "$x" ] && return 0; done
  return 1
}

# Builds the test executables of the workspace but stage 3's crates; writes the lines
# `PACKAGE<TAB>lib|test|bin<TAB>TARGET<TAB>EXECUTABLE<TAB>PACKAGE-DIR` to $work/targets.tsv.
vision_discover() {
  local x=() c
  for c in "${vision_cpu[@]}"; do x+=(--exclude "$c"); done
  "${timed[@]}" cargo test --workspace --locked --no-run --message-format=json "${x[@]}" >"$work/build.json" || return
  python3 - "$work/build.json" >"$work/targets.tsv" <<'EOF'
import json, os, re, sys
seen = set()
for line in open(sys.argv[1]):
    line = line.strip()
    if not line.startswith("{"):
        continue
    m = json.loads(line)
    if m.get("reason") != "compiler-artifact" or not m.get("profile", {}).get("test") or not m.get("executable"):
        continue
    manifest = m["manifest_path"]
    text = open(manifest).read()
    pkg = re.search(r'^\[package\].*?^name\s*=\s*"([^"]+)"', text, re.S | re.M)
    if not pkg:
        sys.exit("cannot read the package name of " + manifest)
    kinds = m["target"]["kind"]
    kind = "lib" if "lib" in kinds or "rlib" in kinds else "test" if "test" in kinds else "bin"
    row = (pkg.group(1), kind, m["target"]["name"], m["executable"], os.path.dirname(manifest))
    if row not in seen:
        seen.add(row)
        print("\t".join(row))
EOF
}

# run_target PACKAGE KIND TARGET [NAME...]: one test target, the whole of it, or only the cases NAME... (libtest --exact).
# A crate of check-run.sh's `cpu` list runs plain cargo test; any other runs through the focused GPU runner.
run_target() {
  local pkg=$1 kind=$2 name=$3 sel=(--lib) tail=()
  shift 3
  [ "$kind" = test ] && sel=(--test "$name")
  [ "$kind" = bin ] && { echo "check-vision: $pkg's binary $name: no focused runner can select it" >&2; return 1; }
  [ "$#" -eq 0 ] || tail=(-- --exact "$@")
  if in_list "$pkg" "${other_cpu[@]}"; then
    "${timed[@]}" cargo test --locked -p "$pkg" "${sel[@]}" ${tail[@]+"${tail[@]}"} </dev/null
  else
    tools/gpu-test.sh -p "$pkg" "${sel[@]}" ${tail[@]+"${tail[@]}"} </dev/null
  fi
}

# Stage 4a: every test target of leo-weights (the weight loader and shm tests), whole, through the focused runner.
weights_tests() {
  local pkg kind name exe dir found=0
  while IFS=$'\t' read -r pkg kind name exe dir; do
    [ "$pkg" = leo-weights ] || continue
    found=1
    echo "check-vision: $pkg $kind $name"
    run_target "$pkg" "$kind" "$name" || return
  done <"$work/targets.tsv" || return
  [ "$found" -eq 1 ] || { echo "check-vision: no leo-weights test target found" >&2; return 1; }
}

# Stage 4c: the vision tests of the other crates. A target whose name contains the word vision runs whole; any other
# runs exactly the cases whose names contain it (listed by the executable, passed with --exact).
vision_tests() {
  # no errexit inside a function run by stage(): every failure returns explicitly
  local pkg kind name exe dir found=0 list names=()
  local word='(^|[^[:alpha:]])vision'
  while IFS=$'\t' read -r pkg kind name exe dir; do
    [ "$pkg" = leo-weights ] && continue   # ran whole in the stage before
    if [ "$kind" = test ] && grep -Eq "$word" <<<"$name"; then
      echo "check-vision: $pkg test target $name (whole)"
      run_target "$pkg" "$kind" "$name" || return
      found=1
      continue
    fi
    # the executable lists its tests from the package directory, as cargo runs it
    list=$(cd "$dir" && "${timed[@]}" "$exe" --list </dev/null) || { echo "check-vision: $exe --list failed" >&2; return 1; }
    names=()
    while IFS= read -r line; do names+=("$line"); done < <(grep -E "${word}.*: test\$" <<<"$list" | sed 's/: test$//' || true)
    [ "${#names[@]}" -gt 0 ] || continue
    found=1
    echo "check-vision: $pkg $kind $name: ${#names[@]} vision test(s)"
    run_target "$pkg" "$kind" "$name" "${names[@]}" || return
  done <"$work/targets.tsv" || return
  if [ "$found" -eq 0 ]; then echo "check-vision: no vision tests found outside the CPU crates of stage 3 (none exist yet)"; fi
}

p=()
for c in "${vision_cpu[@]}"; do p+=(-p "$c"); done
stage fmt "${timed[@]}" cargo fmt --all --check
stage clippy "${timed[@]}" cargo clippy --workspace --all-targets --locked -- -D warnings
stage 'tests, vision-facing CPU crates' "${timed[@]}" cargo nextest run --workspace --locked \
  -E "package(/^($(IFS='|'; echo "${vision_cpu[*]}"))$/)"
stage 'doctests, vision-facing CPU crates' "${timed[@]}" cargo test --doc --locked "${p[@]}"
stage 'build and discovery of the other test executables' vision_discover
stage 'tests, leo-weights (GPU runner; GPU lock waits included)' weights_tests
stage 'tests, leo-rank codec (GPU runner; GPU lock waits included)' run_target leo-rank test codec
stage 'vision tests, other crates (GPU lock waits included)' vision_tests
