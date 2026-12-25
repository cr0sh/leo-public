#!/usr/bin/env python3
"""Derive GPU-W targets from an unthrottled phase or report a completed power calibration session
(tools/power-sweep.sh). Hosts: `lo` is the lock host, `hi` the other host."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from typing import NamedTuple, Optional

PCTS = (85, 70, 55, 40)
HOSTS = ("lo", "hi")
HOST_LABELS = {"lo": "lock host", "hi": "other host"}
STEADY_S = 300
PRESSURES = ("nominal", "moderate", "heavy", "trapping", "sleeping")
GUARD = Path(__file__).with_name("ab-guard.py")


class Thermal(NamedTuple):
    rpm: float
    gpu_w: float
    package_w: float
    temp: Optional[float]
    pressure: str


class Load(NamedTuple):
    start: float
    end: float
    ttft: float
    decode: float
    prefill_share: float
    full_decodes: int
    decodes: int


def jsonl(path, *, allow_partial_tail=False):
    with path.open() as f:
        # The thermal sampler may be terminated midway through its final line, after cooldown.
        return [json.loads(line) for line in f if line.strip() and (not allow_partial_tail or line.endswith('\n'))]


def telemetry(root):
    result = {}
    for host in HOSTS:
        path = root / f"thermal-{host}.jsonl"
        result[host] = jsonl(path, allow_partial_tail=True)
        if any(r.get("schema") != 1 or r.get("event") != "thermal" for r in result[host]):
            raise ValueError(f"{path}: expected schema-v1 thermal events")
    return result


def valid(value):
    return value is not None and math.isfinite(value)


def steady_readings(phase, end, key, label):
    start = end - STEADY_S
    samples = sorted((r["t"], r[key]) for r in phase if r["t"] >= start and valid(r.get(key)))
    times = [t for t, _ in samples]
    # Expected cadence is about two seconds. Refuse a steady statistic over a substantial data gap.
    if not times or times[0] - start > 15 or end - times[-1] > 15 or any(
        b - a > 15 for a, b in zip(times, times[1:])
    ):
        raise ValueError(f"{label}: missing {key} coverage in the last 5 minutes")
    return [value for _, value in samples]


def thermal(rows, start, end, label):
    phase = [row for row in rows if start <= row["t"] < end]
    rpm = median(steady_readings(phase, end, "fan_rpm", label))
    if rpm <= 0:
        raise ValueError(f"{label}: invalid steady RPM {rpm}")
    gpu = mean(steady_readings(phase, end, "gpu_w", label))
    package = mean(steady_readings(phase, end, "package_w", label))
    temp = max((r["temp_c"] for r in phase if valid(r.get("temp_c"))), default=None)
    seen = {r.get("pressure") for r in phase}
    pressure = ", ".join(p for p in PRESSURES if p in seen) or "—"
    return Thermal(rpm, gpu, package, temp, pressure)


def load_stats(directory, target, mix="alternating"):
    subprocess.run([sys.executable, str(GUARD), "--expect", target, str(directory)], check=True)
    label = directory.name
    rows = jsonl(directory / "load.jsonl")
    if len(rows) < 2 or rows[0]["event"] != "start" or rows[-1]["event"] != "end" or rows[0]["mix"] != mix:
        raise ValueError(f"{label}: incomplete load or unexpected request mix")
    start, end = rows[0]["t"], rows[-1]["t"]
    if end - start < 600:
        raise ValueError(f"{label}: load ran for less than 10 minutes")
    prefill, decode, all_decodes = [], [], 0
    wall = {"prefill": 0.0, "decode": 0.0}
    for i, row in enumerate(rows[1:-1]):
        event = row["event"]
        if not (event in wall and start <= row["sent"] <= row["end"] <= end and row["wall_s"] > 0):
            raise ValueError(f"{label}: invalid request sample")
        if mix == "alternating" and event != ("decode" if i % 2 else "prefill"):
            raise ValueError(f"{label}: expected alternating prefill and decode requests")
        wall[event] += row["wall_s"]
        if event == "prefill" and row["tokens"] == 1:
            prefill.append(row["ttft_s"])
        elif event == "decode":
            all_decodes += 1
            # EOS-shortened requests are part of elapsed load, but not of the full 2,048-token rate.
            if row["tokens"] == 2048 and row["finish"] == "length" and (row["decode_tok_s"] or 0) > 0:
                decode.append(row["decode_tok_s"])
    if not prefill or not decode:
        raise ValueError(f"{label}: need complete 16K TTFT and 2,048-token decode samples")
    return Load(start, end, median(prefill), median(decode), wall["prefill"] / sum(wall.values()),
                len(decode), all_decodes)


def derive_targets(rows, unthrottled):
    base = max(
        thermal(rows[h], unthrottled.start, unthrottled.end, f"none/{h}").gpu_w for h in HOSTS
    )
    targets = {pct: int(base * pct / 100 + 0.5) for pct in PCTS}
    if len(set(targets.values())) != len(PCTS) or not all(1 <= w <= 2000 for w in targets.values()):
        raise ValueError(f"unthrottled GPU mean {base:.1f} W does not yield four distinct valid watt targets")
    return base, targets


def recommendation(thermals, loads, targets, base):
    # Each Mac must stay within 1.5× its own idle RPM. Mixed workloads are not ranked against the sweep.
    ratios = {
        name: max(thermals[name][h].rpm / thermals["idle"][h].rpm for h in HOSTS)
        for name in targets
    }
    watts = {name: base if target == "none" else int(target) for name, target in targets.items()}
    eligible = [name for name, ratio in ratios.items() if ratio <= 1.5]
    if eligible:
        best = max(eligible, key=lambda name: (loads[name].decode, watts[name]))
        if best == "none":
            return f"None: unthrottled was fastest within 1.5× idle on both Macs ({ratios[best]:.2f}× worst)."
        return f"{targets[best]} W: fastest measured decode within 1.5× idle on both Macs ({ratios[best]:.2f}× worst)."

    # On an increasing curve, the knee before a steeper rise is farthest below the endpoint line.
    points = sorted(targets, key=watts.__getitem__)
    low, high = points[0], points[-1]
    if watts[high] > watts[low] and ratios[high] > ratios[low]:
        def bend(name):
            fraction = (watts[name] - watts[low]) / (watts[high] - watts[low])
            return ratios[low] + fraction * (ratios[high] - ratios[low]) - ratios[name]

        knee = max(points[1:-1], key=bend)
        if bend(knee) > 0:
            return f"{targets[knee]} W (curve knee, {ratios[knee]:.2f}× worst); no target met the 1.5× limit."
    return "Inconclusive: no target met the 1.5× limit and the curve has no rising knee."


def report(root, rows, baseline, base, derived):
    recorded = [tuple(map(int, line.split())) for line in (root / "targets.tsv").read_text().splitlines()]
    if recorded != list(derived.items()):
        raise ValueError("targets.tsv does not match the unthrottled GPU-W samples")
    idle_start, idle_end = map(float, (root / "idle.txt").read_text().split())
    if idle_end - idle_start < 600:
        raise ValueError("idle baseline did not run for 10 minutes")
    intervals = {"idle": (idle_start, idle_end)}
    targets = {"none": "none", **{f"{pct}-pct": str(w) for pct, w in recorded}}
    all_targets = {**targets, "prefill-heavy": str(derived[70]), "decode-heavy": str(derived[70])}
    loads = {"none": baseline}
    for name, target in all_targets.items():
        mix = name if name.endswith("-heavy") else "alternating"
        if name != "none":
            loads[name] = load_stats(root / f"power-{name}", target, mix)
        intervals[name] = loads[name].start, loads[name].end
    thermals = {
        name: {h: thermal(rows[h], start, end, f"{name}/{h}") for h in HOSTS}
        for name, (start, end) in intervals.items()
    }
    print(f"# Power calibration — `{root.name}`\n")
    print(f"Targets are fractions of **{base:.1f} W**, the higher of the two steady unthrottled GPU means. "
          "RPM is the median of the faster fan; GPU and whole-Mac DC input (package) are means, "
          "all in the final 5 minutes. ΔGPU is measured GPU mean minus target, not an instantaneous limit. "
          "The temperature maximum and thermal states cover each entire phase.\n\n"
          "Throughput and TTFT are client-side medians, shared by both Macs. Decode throughput counts only "
          "full 2,048-token completions. Prefill share is measured by completed request wall time.\n")
    print("| Phase | Target GPU W | Mac | Steady RPM | GPU W | ΔGPU W | Package W | Max °C | Pressure | "
          "Decode tok/s | 16K TTFT (s) | vs none | Full decodes | Prefill share |")
    print("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for name in intervals:
        target = all_targets.get(name, "none")
        speed = "— | — | — | — | —"
        if name in loads:
            lp = loads[name]
            speed = (f"{lp.decode:.1f} | {lp.ttft:.3f} | {lp.decode / baseline.decode:.1%} | "
                     f"{lp.full_decodes}/{lp.decodes} | {lp.prefill_share:.0%}")
        for h in HOSTS:
            th = thermals[name][h]
            temp = f"{th.temp:.1f}" if th.temp is not None else "—"
            delta = f"{th.gpu_w - int(target):+.1f}" if target != "none" else "—"
            print(f"| {name} | {target} | {HOST_LABELS[h]} | {th.rpm:.0f} | {th.gpu_w:.1f} | {delta} | {th.package_w:.1f} | "
                  f"{temp} | {th.pressure} | {speed} |")
    print(f"\n**Suggested target:** {recommendation(thermals, loads, targets, base)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--derive-targets", action="store_true", help="print percent<TAB>watts after power-none")
    ap.add_argument("session", type=Path)
    args = ap.parse_args()
    try:
        rows = telemetry(args.session)
        baseline = load_stats(args.session / "power-none", "none")
        base, derived = derive_targets(rows, baseline)
        if args.derive_targets:
            for pct, watts in derived.items():
                print(f"{pct}\t{watts}")
        else:
            report(args.session, rows, baseline, base, derived)
    except subprocess.CalledProcessError as e:
        raise SystemExit(e.returncode)
    except (OSError, ValueError, KeyError, TypeError) as e:
        ap.exit(1, f"power report: {e}\n")


if __name__ == "__main__":
    main()
