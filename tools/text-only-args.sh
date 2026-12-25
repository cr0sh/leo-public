#!/usr/bin/env bash
# Sourced by the serving benchmark sessions (never run). A 1214 launch serves images by default, which reserves
# rank 0 memory and lowers the prompt limit; text benchmarks pass `--no-vision` to stay comparable with earlier
# results. Builds from before the flag existed reject it, but they are text-only anyway.
#
# text_only_args [BIN_DIR]: prints `--no-vision` when the leo-rank in BIN_DIR (default: on PATH) lists it in its
# `--help` (serving is leo-rank's top-level mode; BIN_DIR is the build the session synced), nothing
# when that build predates the flag. With no leo-rank to ask (a dry run), it prints the flag: the current build's
# behaviour.
text_only_args() {
  local bin=leo-rank
  if [[ -n ${1:-} ]]; then bin=$1/leo-rank; fi
  if ! command -v "$bin" > /dev/null 2>&1; then
    printf '%s\n' --no-vision
    return
  fi
  if "$bin" --help 2> /dev/null | grep -q -- '--no-vision'; then printf '%s\n' --no-vision; fi
}
