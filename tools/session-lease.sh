#!/usr/bin/env bash
# Sourced by the two-Mac measurement sessions (never run): the lease a session needs, checked with `leoctl lease verify`.
# `leoctl segment` is refused under a lease; an attach lease that verifies proves more, that this session holds the
# resident segment's generation and that its holder answers.

# session_lease LEOCTL COMMAND: prints the lease's event (one JSON line: grant, hosts, timed, shm, generation) when this
# process runs under a lease of both hosts, timed exclusive, attached to the resident segment. Otherwise says how to
# run the session (COMMAND: the arguments after the lease's scope) and returns 2.
session_lease() {
  local lease
  lease=$("$1" --json lease verify) || lease=
  if [[ -n $lease ]] && jq -ce 'select(.schema == 1 and .event == "lease" and (.hosts | length) == 2
      and .timed == "exclusive" and .shm == "attach" and .generation != null)' <<< "$lease"; then
    return 0
  fi
  {
    echo 'this session needs a lease of both hosts, timed exclusive, attached to the resident weights'
    [[ -z $lease ]] || echo "it runs under: $lease"
    echo "hold the weights first (leoctl hold), then: leoctl acquire --hosts all --timed exclusive --shm attach $2"
  } >&2
  return 2
}

# lease_build DIR: the build in DIR (its alias symlinks in place), which the session will sync, can read this lease. A
# build from before leases cannot sync or launch under one.
lease_build() {
  "$1/leoctl" --json lease verify > /dev/null && return
  echo "$1/leoctl cannot verify this session's lease: a session under a lease cannot sync that build" >&2
  return 2
}
