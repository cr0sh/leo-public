#!/usr/bin/env python3
"""Samples this Mac's memory every INTERVAL seconds (default 0.25) to stdout, one JSON line per sample (unix ms stamps, so the
lines line up with `--mem-trace`'s `t_ms`), until killed or DURATION seconds have passed:

  avail_gb         leo-shm's `available_bytes` (free + speculative + purgeable + reusable + the inactive file
                   cache, capped as `VmCounts::available_bytes` does): the number the memory floors are about
  free_inactive_gb vm_stat's free + inactive, the upper bound earlier sweeps recorded
  wired_gb         wired pages
  free_gb, speculative_gb, purgeable_gb, reusable_gb   the page counts `avail_gb` is built from
  inactive_gb      inactive pages (vm_stat), of which `avail_gb` counts min(inactive, file_backed - speculative)
  active_gb        active pages (vm_stat)
  file_backed_gb   file-backed (external) pages: the file cache, active and inactive
  anonymous_gb     anonymous pages (internal)
  compressed_gb    pages held by the compressor
  (file_backed_gb and anonymous_gb split reclaimable file cache from live memory; a prefill's Engram reads fill the
  former)
  total_gb         free + speculative + purgeable + reusable + the whole file cache: moving file cache between the kernel's queues
                   does not change it
  quarter_gb       total_gb and a quarter of the process pages it does not hold
  steady_gb        what leo-rank's steady.rs makes of them at a 24 GB floor: min(avail_gb, quarter_gb - 24), 0 with under 24 GB of
                   inactive cache; the server's own figure only when its leo.toml has floor_gb = 24
  gpu_alloc_gb / gpu_in_use_gb   IOGPU's "Alloc system memory" / "In use system memory" (ioreg IOAccelerator)

With --fast MS, lines with only t_ms, total_gb and quarter_gb are printed between those, every MS milliseconds. They read live
counters in this process, so they start no command and wait for nothing.
With --floor GB and --kill PID[,PID], the first sample whose avail_gb is below GB sends SIGTERM to those processes
(the watchdog of a probe run on one Mac).

  tools/mem-sample.py [--interval S] [--duration S] [--fast MS] [--floor GB --kill PID[,PID]]
"""
import argparse
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

PAGE = 16384
GB = 1e9
FLOOR = 24
COUNTS = [
    "vm.page_free_count",
    "vm.page_speculative_count",
    "vm.page_purgeable_count",
    "vm.page_reusable_count",
    "vm.page_pageable_external_count",
    "vm.page_pageable_internal_count",
]


def counts():
    """COUNTS as they are now, in pages."""
    libc, out = ctypes.CDLL(None), []
    for name in COUNTS:
        v, n = ctypes.c_uint64(0), ctypes.c_size_t(8)  # one of them is that wide
        if libc.sysctlbyname(name.encode(), ctypes.byref(v), ctypes.byref(n), None, 0) != 0:
            raise OSError(name)
        out.append(v.value)
    return out


def totals(free, spec, purge, reuse, ext, internal):
    """(total_gb, quarter_gb) of these page counts."""
    total = free + purge + reuse + max(ext, spec)
    return total * PAGE / GB, (total + max(0, internal - reuse - purge) / 4) * PAGE / GB


def steady(avail, quarter, inactive_file):
    return 0.0 if inactive_file < FLOOR else max(0.0, min(avail, quarter - FLOOR))


def vm_stat():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"^Pages ([a-z ]+):\s+(\d+)\.", out, re.M)}


def gpu():
    out = subprocess.run(
        ["ioreg", "-r", "-d", "1", "-c", "IOAccelerator", "-w0"], capture_output=True, text=True
    ).stdout

    def get(key):
        m = re.search(rf'"{key}"=(\d+)', out)
        return int(m.group(1)) if m else 0

    return get("Alloc system memory"), get("In use system memory")


def sample():
    now = counts()
    free, spec, purge, reuse, ext, internal = now
    v = vm_stat()
    inactive = v.get("inactive", 0)
    inactive_file = min(inactive, max(ext - spec, 0))
    avail = free + spec + purge + reuse + inactive_file
    total, quarter = totals(*now)
    alloc, in_use = gpu()
    return {
        "t_ms": int(time.time() * 1000),
        "avail_gb": round(avail * PAGE / GB, 2),
        "free_inactive_gb": round((v.get("free", 0) + inactive) * PAGE / GB, 2),
        "wired_gb": round(v.get("wired down", 0) * PAGE / GB, 2),
        "free_gb": round(free * PAGE / GB, 2),
        "speculative_gb": round(spec * PAGE / GB, 2),
        "purgeable_gb": round(purge * PAGE / GB, 2),
        "reusable_gb": round(reuse * PAGE / GB, 2),
        "inactive_gb": round(inactive * PAGE / GB, 2),
        "active_gb": round(v.get("active", 0) * PAGE / GB, 2),
        "file_backed_gb": round(ext * PAGE / GB, 2),
        "anonymous_gb": round(internal * PAGE / GB, 2),
        "compressed_gb": round(v.get("occupied by compressor", 0) * PAGE / GB, 2),
        "total_gb": round(total, 3),
        "quarter_gb": round(quarter, 3),
        "steady_gb": round(steady(avail * PAGE / GB, quarter, inactive_file * PAGE / GB), 2),
        "gpu_alloc_gb": round(alloc / GB, 2),
        "gpu_in_use_gb": round(in_use / GB, 2),
    }


def fast(period, end, out):
    """The compact lines, `period` seconds apart, from a thread of its own."""
    due = time.monotonic()
    while time.time() < end:
        total, quarter = totals(*counts())
        out(f'{{"t_ms": {time.time() * 1000:.1f}, "total_gb": {total:.3f}, "quarter_gb": {quarter:.3f}}}\n')
        due = max(due + period, time.monotonic())
        time.sleep(due - time.monotonic() if due > time.monotonic() else 0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=0.25)
    ap.add_argument("--duration", type=float, default=7200)
    ap.add_argument("--fast", type=float, metavar="MS")
    ap.add_argument("--floor", type=float)
    ap.add_argument("--kill", default="")
    a = ap.parse_args()
    pids = [int(p) for p in a.kill.split(",") if p]
    end = time.time() + a.duration
    killed = False
    lock = threading.Lock()

    def out(line):
        with lock:
            sys.stdout.write(line)
            sys.stdout.flush()

    if a.fast:
        threading.Thread(target=fast, args=(a.fast / 1000, end, out), daemon=True).start()
    while time.time() < end:
        s = sample()
        out(json.dumps(s) + "\n")
        if a.floor is not None and not killed and s["avail_gb"] < a.floor:
            killed = True
            out(json.dumps({"t_ms": s["t_ms"], "event": "floor", "avail_gb": s["avail_gb"], "pids": pids}) + "\n")
            for p in pids:
                try:
                    os.kill(p, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        time.sleep(a.interval)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, BrokenPipeError):
        sys.exit(0)
