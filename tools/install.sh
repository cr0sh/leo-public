#!/bin/bash
# Installs the multicall `leo` executable from this checkout with `cargo install --locked --path crates/leo --bin leo`
# and points the tool names at it: `leo-rank`, `leo-shmd` and `leoctl` become relative symlinks to `leo` in the same
# bin dir (tools/link-aliases.sh). Only `leo` is installed: the package's other executable, `leo-check` (the check's
# two-host GPU test runner), runs from the build tree. Extra arguments go to `cargo install`, e.g.
# `tools/install.sh --root /tmp/leo` or `--force`. Then run `leoctl sync` (with the installed bin dir first on PATH) to
# copy `leo` to the other hosts.
#
# The bin dir is <root>/bin: `--root DIR` (relative to the caller's directory), else $CARGO_INSTALL_ROOT, else
# $CARGO_HOME, else ~/.cargo. The root is always passed to cargo explicitly, so an `install.root` in a cargo config
# is not used: pass --root to install elsewhere.
# cargo writes `leo` to a staging file and renames it into place, and each alias is replaced by rename(2) too, so a
# running rank or holder keeps its inode and the three names switch to the new build together.
# Never `cargo uninstall` the old leo-rank, leo-shm or leoctl packages: cargo would delete these aliases (docs/ops.md
# section 2, rollback).
set -euo pipefail
caller=$PWD
cd "$(dirname "$0")/.."
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}"

die() {
  echo "install.sh: $*" >&2
  exit 1
}

args=()
root=
while [ $# -gt 0 ]; do
  case "$1" in
    --root)
      [ $# -ge 2 ] || die "--root needs a directory"
      root=$2
      shift 2
      ;;
    --root=*)
      root=${1#--root=}
      shift
      ;;
    *)
      args+=("$1")
      shift
      ;;
  esac
done
if [ -z "$root" ]; then root=${CARGO_INSTALL_ROOT:-${CARGO_HOME:-$HOME/.cargo}}; fi
case "$root" in /*) ;; *) root=$caller/$root ;; esac
bin=$root/bin

# Refuse before building anything if a name is taken by something rename(2) cannot replace.
for n in leo leo-rank leo-shmd leoctl; do
  if [ -d "$bin/$n" ] && [ ! -L "$bin/$n" ]; then die "$bin/$n is a directory"; fi
done

cargo install --locked --path crates/leo --bin leo --root "$root" ${args[@]+"${args[@]}"}
tools/link-aliases.sh --install "$bin"
for n in leo-rank leo-shmd leoctl; do
  "$bin/$n" --help >/dev/null || die "$bin/$n --help failed"
done
if command -v codesign >/dev/null; then codesign -v "$bin/leo"; fi
echo "install.sh: $bin/leo ($(shasum -a 256 "$bin/leo" | cut -d' ' -f1)); leo-rank leo-shmd leoctl -> leo" >&2
