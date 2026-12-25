#!/bin/bash
# tools/link-aliases.sh [--allow-old | --install] DIR: points the tool names leo-rank, leo-shmd and leoctl in DIR at
# the multicall executable DIR/leo, as relative symlinks (`leo-rank -> leo`), the layout `leoctl sync` copies. Each
# name is replaced by rename(2) of a fresh symlink, so a process started through the old file keeps its inode and
# nothing is written through an existing symlink. Names that already point at `leo` are left alone. Leftover regular
# leo-rank, leo-shmd or leoctl files older than DIR/leo (e.g. in a target/release that built the separate binaries
# before) are replaced; one newer than DIR/leo is refused (both layouts built into one dir: which one is meant is
# unclear), except with --install (tools/install.sh: the regular files are an older install it replaces on purpose).
# Without `leo` in DIR the script fails, unless --allow-old: then DIR is a prebuilt arm of a revision from before the
# multicall executable and must hold the three regular binaries; it is left unchanged.
# Used by tools/install.sh and by the session scripts before they put a bin dir first on PATH (a worktree's own
# target/release without --allow-old, so stale separate binaries there are never synced).
set -euo pipefail
allow_old=0
install=0
case "${1:-}" in
  --allow-old)
    allow_old=1
    shift
    ;;
  --install)
    install=1
    shift
    ;;
esac
[ $# -eq 1 ] || {
  echo 'usage: tools/link-aliases.sh [--allow-old | --install] DIR' >&2
  exit 2
}
dir=$1
aliases=(leo-rank leo-shmd leoctl)
die() {
  echo "link-aliases.sh: $*" >&2
  exit 1
}

if [ ! -e "$dir/leo" ] && [ ! -L "$dir/leo" ]; then
  ((allow_old)) || die "no $dir/leo (build it: cargo build --release -p leo)"
  for n in "${aliases[@]}"; do
    [ -f "$dir/$n" ] && [ -x "$dir/$n" ] && [ ! -L "$dir/$n" ] || die "$dir has no leo and no regular $n"
  done
  exit 0
fi
[ -f "$dir/leo" ] && [ ! -L "$dir/leo" ] && [ -x "$dir/leo" ] || die "$dir/leo is not a regular executable file"
for n in "${aliases[@]}"; do
  p=$dir/$n
  if [ -L "$p" ]; then continue; fi
  if [ -d "$p" ]; then die "$p is a directory"; fi
  if ((!install)) && [ -e "$p" ] && [ "$p" -nt "$dir/leo" ]; then
    die "$p is a regular file newer than $dir/leo: remove the stale one"
  fi
done

tmp=
trap 'if [ -n "$tmp" ]; then rm -f "$tmp"; fi' EXIT
for n in "${aliases[@]}"; do
  p=$dir/$n
  if [ -L "$p" ] && [ "$(readlink "$p")" = leo ]; then continue; fi
  tmp=$dir/.$n.new.$$
  rm -f "$tmp"
  ln -s leo "$tmp"
  # rename(2) replaces a regular file or a symlink itself (never follows it; `mv` would move into a symlinked dir).
  perl -e 'rename $ARGV[0], $ARGV[1] or die "rename $ARGV[0] -> $ARGV[1]: $!\n"' "$tmp" "$p"
  tmp=
  [ "$(readlink "$p")" = leo ] || die "$p is not a symlink to leo"
done
