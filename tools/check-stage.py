#!/usr/bin/env python3
"""Stage nextest GPU executables from stdin's binaries-only list; emit the rewritten list.

Metal shader-cache hits depend on the executable directory. Keep the warm-up and
GPU tests side by side at stable paths across worktrees. check-run.sh holds the
GPU lock through staging and execution, even when nested under a lease. Always
replace the binaries; no tests are selected or skipped here. Leave CPU paths,
Cargo metadata, non-test executables and package working directories untouched.

--pin-tree WORK and --pin-build WORK STORE mark the inputs before building and
before listing tests. leo-check can then stage that same build without Cargo.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote


def stamp(path):
    s = path.lstat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def nextest():
    exe = Path(shutil.which("cargo-nextest")).resolve(strict=True)
    return [str(exe), stamp(exe)]


def require_resident():
    # A cheap hint before splitting. The pinned helper checks fresh status,
    # including the epoch, queue and both live generations, before staging.
    probe = subprocess.run(["leoctl", "--json", "segment"], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=5)
    if probe.returncode:
        raise ValueError(f"no confirmed resident segment (leoctl segment exited {probe.returncode})")
    for line in probe.stdout.splitlines():
        event = json.loads(line)
        if isinstance(event, dict) and event.get("event") == "segment" and event.get("state") == "resident":
            return
    raise ValueError("weights not resident on both hosts")


def pin_tree(work):
    # No built helper yet. Match stage::tree's paths; it checks the set and
    # stamps again, validates links and applies the untracked file limits.
    files = subprocess.check_output(["git", "--no-optional-locks", "-c", "core.fsmonitor=false",
                                     "ls-files", "-z", "--cached", "--others", "--exclude-standard"])
    tree = {}
    for name in files.decode().split("\0"):
        if name and not name.startswith("target/"):
            try:
                tree[name] = stamp(Path(name))
            except (FileNotFoundError, NotADirectoryError):
                pass  # deleted but still indexed
    (work / "tree.json").write_text(json.dumps(dict(files=tree, nextest=nextest())))


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def pin_build(work, store):
    # Audit and transfer only the native slice; lipo preserves its signature.
    runner = json.loads((work / "tree.json").read_text())["nextest"]
    exe = Path(runner[0])
    copy = work / "cargo-nextest"
    if subprocess.check_output(["/usr/bin/lipo", "-archs", exe]).split() == [b"arm64"]:
        shutil.copy(exe, copy)
    else:
        subprocess.run(["/usr/bin/lipo", exe, "-thin", "arm64", "-output", copy], check=True)
    if nextest() != runner:
        raise ValueError("cargo-nextest changed during build")
    debug = store.parent.parent / "debug"
    # Admission and staging must keep running this same helper, even if Cargo rebuilds it.
    shutil.copy(debug / "leo-check", work / "leo-check")
    bins = (store / "bins.json").read_bytes()
    model = json.loads(bins)["rust-binaries"]["leo-model"]
    hashes = {"bins.json": hashlib.sha256(bins).hexdigest(), "cargo.json": digest(store / "cargo.json"),
              "leo-model": digest(Path(model["binary-path"])), "cargo-nextest": digest(copy),
              "leo-check": digest(work / "leo-check")}
    for name in ("warm-test-gpu", "prepare-test-fixtures"):
        hashes[name] = digest(debug / "examples" / name)
    (work / "build.json").write_text(json.dumps(hashes))


def stage(metadata, directory, warmup, cpu):
    if directory.name != "check-bin" or directory.is_symlink():
        raise ValueError(f"not a check staging directory: {directory}")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Interrupted copies may leave TemporaryDirectory's tmpXXXXXXXX directories.
    # Only this holder can be staging. Never traverse a substituted symlink.
    for path in directory.iterdir():
        if re.fullmatch(r"tmp[a-z0-9_]{8}", path.name) and not path.is_symlink() and path.is_dir():
            shutil.rmtree(path)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        def clone(source, name):
            dest = Path(tmp) / name
            if dest.exists():
                raise ValueError(f"duplicate staged binary: {name}")
            # APFS clone, retaining the signature and executable mode.
            subprocess.run(["/bin/cp", "-c", source, dest], check=True)
            return str(directory / name)

        clone(warmup, "warm-test-gpu")
        for binary_id, binary in metadata["rust-binaries"].items():
            if binary_id.partition("::")[0] not in cpu:
                binary["binary-path"] = clone(binary["binary-path"], "test-" + quote(binary_id, safe=""))
        for path in Path(tmp).iterdir():
            path.replace(directory / path.name)


if __name__ == "__main__":
    try:
        if sys.argv[1] == "--pin-tree":
            require_resident()
            sys.exit(pin_tree(Path(sys.argv[2])))
        if sys.argv[1] == "--pin-build":
            sys.exit(pin_build(Path(sys.argv[2]), Path(sys.argv[3])))
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
        print(str(error).partition("\n")[0])
        sys.exit(1)
    metadata = json.load(sys.stdin)
    stage(metadata, Path(sys.argv[1]).absolute(), sys.argv[2], set(sys.argv[3:]))
    json.dump(metadata, sys.stdout)
