#!/usr/bin/env python3
"""Page-cache residency of the Engram tables (or any files) on this Mac, by mincore; standard library, Python 3.9.

  tools/engram-pages.py snap FILE...            # one JSON line: resident pages per file, vm_stat's page counts
  tools/engram-pages.py serve [--pid P] FILE... # the same per `snap` line on stdin, with the pages new / gone since the
                                                # snapshot before and process P's disk reads; ends at EOF
  tools/engram-pages.py evict --yes FILE...     # drop the files' clean pages, counts before and after
  tools/engram-pages.py --self-test             # on scratch files of its own

mincore on a shared read-only mapping reads the VM object's page state: nothing is faulted in, and the count covers
pages that any process or a read() brought in. `evict` is msync(MS_INVALIDATE) on such a mapping: it needs no
privileges, writes nothing, and drops only unwired pages of these files. A process that maps them keeps working and
faults them in again. It changes what every other user of the files measures: use it only inside your own exclusive
lease (docs/ops.md, "Prefill baseline and time budget"), on the files you name, with --yes.
"""

import ctypes
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

PAGE = os.sysconf("SC_PAGESIZE")
SPAN = 1 << 30  # bytes per mincore call: the calls run in parallel
THREADS = 8
INCORE = bytes(i & 1 for i in range(256))  # MINCORE_INCORE
MS_INVALIDATE = 0x2
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]


def check(ok, what):
    if not ok:
        raise OSError(ctypes.get_errno(), f"{what}: {os.strerror(ctypes.get_errno())}")


class File:
    def __init__(self, path):
        fd = os.open(path, os.O_RDONLY)
        self.name, self.n = os.path.basename(path), os.fstat(fd).st_size
        self.addr = libc.mmap(None, self.n, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
        check(self.addr != ctypes.c_void_p(-1).value, f"mmap {path}")
        os.close(fd)
        self.pages = (self.n + PAGE - 1) // PAGE
        self.vec = ctypes.create_string_buffer(self.pages)
        self.last = None

    def pieces(self):
        return [(self, o) for o in range(0, self.n, SPAN)]

    def probe(self, o):
        at = ctypes.addressof(self.vec) + o // PAGE
        check(libc.mincore(self.addr + o, min(SPAN, self.n - o), at) == 0, "mincore")

    def counts(self):
        """Resident pages, and the change since the last call (None on the first)."""
        bits = self.vec.raw.translate(INCORE)
        now, last = int.from_bytes(bits, "little"), self.last
        self.last = now
        out = dict(file=self.name, pages=self.pages, resident=bits.count(1), new=None, gone=None)
        if last is not None:
            both = (now & last).to_bytes(self.pages, "little").count(1)
            out["new"] = out["resident"] - both
            out["gone"] = last.to_bytes(self.pages, "little").count(1) - both
        return out


def vm():
    """vm_stat's page counts used here, in bytes, and its cumulative page-ins (pages)."""
    keys = {"Pages free": "free", "File-backed pages": "file_backed", "Anonymous pages": "anonymous",
            "Pages wired down": "wired", "Pages speculative": "speculative", "Pageins": "pageins"}
    out = {}
    for line in subprocess.run(["vm_stat"], check=True, capture_output=True, text=True).stdout.splitlines():
        k, _, v = line.partition(":")
        if k in keys:
            out[keys[k]] = int(v.strip(" .")) * (1 if k == "Pageins" else PAGE)
    return out


def disk(pid):
    """Process totals (proc_pid_rusage, RUSAGE_INFO_V2): physical bytes read, by read() and by page faults alike, and
    page-ins (faults only)."""
    raw = (ctypes.c_uint64 * 20)()  # a 16-byte uuid, then 18 counters
    check(libc.proc_pid_rusage(pid, 2, raw) == 0, f"proc_pid_rusage {pid}")
    return dict(read_bytes=raw[18], pageins=raw[6])


def snap(files, pool, pid=None):
    t0 = time.time()
    io = disk(pid) if pid else None
    list(pool.map(lambda x: x[0].probe(x[1]), [p for f in files for p in f.pieces()]))
    tables = [f.counts() for f in files]
    return dict(at=t0, io=io, tables=tables, vm=vm(), ms=1e3 * (time.time() - t0))


def evict(files, pool):
    before = snap(files, pool)
    for f in files:
        check(libc.msync(f.addr, f.n, MS_INVALIDATE) == 0, "msync")
    return dict(before=before, after=snap(files, pool))


def self_test():
    import tempfile

    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(THREADS) as pool:
        path = os.path.join(d, "f")
        with open(path, "wb") as f:
            f.write(os.urandom(64 * PAGE + 5))
            os.fsync(f.fileno())
        f = File(path)
        r = evict([f], pool)
        assert r["before"]["tables"][0]["resident"] == f.pages == 65 and r["after"]["tables"][0]["resident"] == 0, r
        assert snap([f], pool)["tables"][0]["resident"] == 0, "a snapshot faulted pages in"
        ctypes.string_at(f.addr + 9 * PAGE, 1)
        t = snap([f], pool)["tables"][0]
        assert 1 <= t["new"] == t["resident"] <= f.pages and t["gone"] == 0, t
        a = disk(os.getpid())
        ctypes.string_at(f.addr, f.n)
        evict([f], pool)
        with open(path, "rb") as g:
            g.read()
        b = disk(os.getpid())["read_bytes"]
        ctypes.string_at(f.addr, f.n)
        assert b - a["read_bytes"] >= f.n and disk(os.getpid())["read_bytes"] == b, "disk reads are not counted once"
        t = evict([f], pool)["after"]["tables"][0]
        assert t["gone"] >= 1 and t["new"] == 0, t
    print("self-test ok")


def main(argv):
    if argv == ["--self-test"]:
        return self_test()
    cmd, paths, pid = (argv or [""])[0], [a for a in argv[1:] if a != "--yes"], None
    if cmd == "serve" and paths[:1] == ["--pid"]:
        pid, paths = int(paths[1]), paths[2:]
    if cmd not in ("snap", "serve", "evict") or not paths or (cmd == "evict") != ("--yes" in argv):
        raise SystemExit(__doc__)
    with ThreadPoolExecutor(THREADS) as pool:
        files = [File(os.path.expanduser(p)) for p in paths]
        if cmd == "serve":
            for line in sys.stdin:
                if line.strip() == "snap":
                    print(json.dumps(snap(files, pool, pid)), flush=True)
        else:
            print(json.dumps((snap if cmd == "snap" else evict)(files, pool)))


if __name__ == "__main__":
    main(sys.argv[1:])
