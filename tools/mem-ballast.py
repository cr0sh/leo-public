#!/usr/bin/env python3
"""Holds anonymous memory (random content, not locked) until SIGTERM or DURATION seconds, to put a Mac under memory
pressure for a probe. Prints one JSON line when the pages are resident (`ballast`) and one at exit. Run it with
tools/mem-sample.py --floor GB --kill <this PID> as its watchdog (docs/ops.md section 3).

  tools/mem-ballast.py GB [--duration S] [--until-raw GB]

With --until-raw X, GB is a cap and the ballast sizes itself live to hold this Mac's available memory
(tools/mem-sample.py's `avail_gb`) at X: it grows in 128 MiB pieces, slowly within 6 GB of X because the counters lag
a few seconds behind, never takes available memory below 25.5 GB, and keeps adjusting (grows when above X + 0.3,
gives a piece back when below X − 0.7) for the whole run; `ballast` is printed once the figure has stayed inside that
band for three readings. A Mac gives some file cache and compressed memory back before available memory falls one for
one, and keeps reclaiming a few seconds after the fill, so a fixed size does not land on a target.
"""
import argparse
import importlib.util
import json
import mmap
import os
import signal
import sys
import time

PIECE = 128 << 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gb", type=float)
    ap.add_argument("--duration", type=float, default=600)
    ap.add_argument("--until-raw", type=float)
    a = ap.parse_args()
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    # Random pages: the memory compressor would shrink pages of zeros or one repeated byte to almost nothing. One random
    # piece is copied into every mapping (a page's content is what compresses, not the repetition between pages).
    piece = os.urandom(PIECE)
    maps = []
    cap = int(a.gb * 1e9) // PIECE

    def add():
        m = mmap.mmap(-1, PIECE)
        m[:] = piece
        maps.append(m)

    def say(event):
        print(json.dumps({"event": event, "gb": round(len(maps) * PIECE / 1e9, 2), "t_ms": int(time.time() * 1000)}), flush=True)

    end = time.time() + a.duration
    if a.until_raw is None:
        while len(maps) < cap and not stop:
            add()
        say("ballast")
        while not stop and time.time() < end:
            time.sleep(0.2)
    else:
        spec = importlib.util.spec_from_file_location("mem_sample", os.path.join(os.path.dirname(os.path.abspath(__file__)), "mem-sample.py"))
        sampler = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sampler)
        target = max(a.until_raw, 25.5)
        steady = 0
        said = False
        while not stop and time.time() < end:
            avail = sampler.sample()["avail_gb"]
            if avail > target + 0.3 and len(maps) < cap:
                add()
                steady = 0
                if avail <= target + 6:
                    time.sleep(0.4)  # the counters lag: go slowly near the target
            elif avail < target - 0.7 and maps:
                maps.pop().close()
                steady = 0
                time.sleep(0.4)
            else:
                steady += 1
                time.sleep(0.4)
            if steady >= 3 and not said:
                said = True
                say("ballast")
        if not said:
            say("ballast")
    say("ballast-exit")


if __name__ == "__main__":
    sys.exit(main())
