#!/usr/bin/env python3
"""Memory each served request consumed, per rank, as a Markdown table (tools/mem-session.sh's report step).

  tools/mem-report.py SESSION_DIR [--date YYYY-MM-DD]

SESSION_DIR holds `client.jsonl` (tools/mem-client.py's lines, tagged with `phase` by mem-session.sh), `runs.txt`
(`serve-<phase>=<run dir>`), `mem-a.jsonl` and `mem-b.jsonl` (tools/mem-sample.py on rank 0's and rank 1's Mac).
Each rank's log in the run dir gives its `idle memory sample` lines (the guard's inputs: raw, mlx_cache, mlx_active,
prefix_used, prefix_budget, effective) and its `mem-trace` lines (active, cache, peak, avail per half-layer).

For a request sent at S and ended at E, on each rank:
  A_eff before   the last idle sample's `effective` before S: what the guard budgeted from
  raw before     that sample's raw available (the system's, before the MLX cache credit and the prefix reserve)
  min raw        the lowest `avail_gb` of the Mac's sampler (or of the trace's `avail`, when lower) in [S, E]
  consumed       A_eff before - min raw: how far the request pushed the raw figure under the guard's budget
  live           the idle sample's `mlx_active` (MLX arrays alive before the request: KV, buffers kept by the engine)
  peak           the highest active and peak of the trace in [S, E] (the live state plus the transient)
  cache          the idle sample's `mlx_cache` -> the highest trace `cache`
  drop           raw before - min raw
  d_active       peak - live: the transient of the prefill over the live state (live includes the weights)
  d_cache        the highest trace `cache` in [S, E], minus the idle sample's `mlx_cache`
  d_mlx          the highest active + cache at a drained half, minus the idle sample's active + cache (the two highs
                 do not coincide, so it is below d_active + d_cache)
  raw end        the sampler's `avail_gb` at E; raw end+30s the last sample within 30 s after E (pages that MLX released
                 return to the figure late; see docs/ops.md)
  d_file         the highest sampler `file_backed_gb` in [S, E] minus the one at S (file cache the prefill filled)
  d_other        drop - d_mlx - d_file: what the split above leaves (anonymous memory,
                 wired non-MLX, the prefix tier, a stale or lagging counter)
A second table has, for requests that ran under samplers with `--fast`, what sets the prices of deep prefix hits (docs/ops.md, "Hits
past the envelope"): from the last fast line before S to the lowest one in [S, E],
  fall T, T+P/4  of total_gb and of quarter_gb
  refill         the cache limit of rank 0's `admission memory` line in [S, E], less the idle sample's `mlx_cache`
  growth         the larger fall - refill
  steady         the sampler's steady_gb at S; lowest avail: its lowest avail_gb in [S, E]; compressor: its growth in [S, E]
All in GB (1e9). Concurrent requests overlap: their rows share one window and one consumption.
"""
import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

GB = 1e9
ANSI = re.compile(r"\x1b\[[0-9;]*m")
KV = re.compile(r"(\w+)=(\d+)")


def jsonl(path):
    out = []
    try:
        for line in open(path):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass  # a partial line of a live write
    except OSError:
        pass
    return out


def log_lines(path):
    """(unix ms, kind, {field: int}) for `idle memory sample` (kind idle) and `mem-trace` (kind trace) lines."""
    out = []
    try:
        text = open(path, errors="replace").read()
    except OSError:
        return out
    for raw in text.splitlines():
        line = ANSI.sub("", raw)
        if line.startswith("mem-trace "):
            f = {k: int(v) for k, v in KV.findall(line)}
            out.append((f.get("t_ms", 0), "trace", f))
        elif "idle memory sample" in line or "admission memory" in line:
            ts = line.split()[0]
            try:
                ms = int(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1000)
            except ValueError:
                continue
            out.append((ms, "idle" if "idle" in line else "admission", {k: int(v) for k, v in KV.findall(line)}))
    return out


def rank_window(samples, lines, send, end):
    """The window's numbers for one rank, or None without samples."""
    inside = [s for s in samples if "avail_gb" in s and send <= s["t_ms"] <= end]
    before = [s for s in samples if "file_backed_gb" in s and s["t_ms"] <= send]
    if not inside or not before:
        return None
    idle = [f for ms, k, f in lines if k == "idle" and ms <= send]
    trace = [f for ms, k, f in lines if k == "trace" and send <= ms <= end]
    i = idle[-1] if idle else {}
    b = before[-1]
    min_raw = min(s["avail_gb"] for s in inside)
    min_raw = min([min_raw] + [f["avail"] / GB for f in trace if "avail" in f])
    raw_before = i["raw"] / GB if "raw" in i else b["avail_gb"]
    a_eff = i["effective"] / GB if "effective" in i else None
    d_active = d_cache = d_other = peak = cache_max = None
    if trace and i:
        peak = max(max(f["active"], f["peak"]) for f in trace) / GB
        cache_max = max(f["cache"] for f in trace) / GB
        d_active = (max(max(f["active"], f["peak"]) for f in trace) - i["mlx_active"]) / GB
        d_cache = (max(f["cache"] for f in trace) - i["mlx_cache"]) / GB
    d_file = max(s.get("file_backed_gb", 0) for s in inside) - b["file_backed_gb"]
    after = [x for x in samples if "avail_gb" in x and end < x["t_ms"] <= end + 30_000]
    raw_end = [x for x in samples if "avail_gb" in x and x["t_ms"] <= end][-1]["avail_gb"]
    raw_late = after[-1]["avail_gb"] if after else None
    raw_max_after = max((x["avail_gb"] for x in after), default=None)
    d_mlx = None
    if trace and i:
        # active + cache at a drained half: the memory MLX held then (the peak and the cache's high do not coincide)
        d_mlx = (max(f["active"] + f["cache"] for f in trace) - i["mlx_active"] - i["mlx_cache"]) / GB
        d_other = (raw_before - min_raw) - d_mlx - d_file
    return {
        "a_eff": a_eff,
        "raw_before": raw_before,
        "min_raw": min_raw,
        "consumed": None if a_eff is None else a_eff - min_raw,
        "live": i["mlx_active"] / GB if i else None,
        "peak": peak,
        "cache_before": i["mlx_cache"] / GB if i else None,
        "cache_max": cache_max,
        "drop": raw_before - min_raw,
        "raw_end": raw_end,
        "raw_late": raw_late,
        "raw_max_after": raw_max_after,
        "d_mlx": d_mlx,
        "d_active": d_active,
        "d_cache": d_cache,
        "d_file": d_file,
        "d_other": d_other,
        "prefix": None if not i else (i["prefix_used"] / GB, i["prefix_budget"] / GB),
    }


def growth(samples, lines, admissions, send, end):
    """The second table's numbers of one rank, or None without fast samples or an admission."""
    quick = [s for s in samples if "total_gb" in s]
    first = [s for s in quick if s["t_ms"] <= send]
    inside = [s for s in quick if send <= s["t_ms"] <= end]
    slow = [s for s in samples if "avail_gb" in s and "steady_gb" in s and s["t_ms"] <= end]
    before = [s for s in slow if s["t_ms"] <= send]
    limits = [f["cache_limit"] for ms, k, f in admissions if k == "admission" and send <= ms <= end]
    idle = [f for ms, k, f in lines if k == "idle" and ms <= send]
    if not first or not inside or not before or not limits or not idle:
        return None
    falls = [first[-1][k] - min(s[k] for s in inside) for k in ("total_gb", "quarter_gb")]
    refill = max(0, limits[0] - idle[-1]["mlx_cache"]) / GB
    during = [before[-1], *(s for s in slow if s["t_ms"] > send)]
    return {
        "falls": falls,
        "limit": limits[0] / GB,
        "refill": refill,
        "growth": max(falls) - refill,
        "steady": before[-1]["steady_gb"],
        "lowest": min(s["avail_gb"] for s in during),
        "compressor": max(s["compressed_gb"] for s in during) - before[-1]["compressed_gb"],
        "gap_ms": max(b["t_ms"] - a["t_ms"] for a, b in zip([first[-1], *inside], inside)),
    }

def cell(v, digits=2):
    return "-" if v is None else f"{v:.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    a = ap.parse_args()
    d = Path(a.session)
    reqs = jsonl(d / "client.jsonl")
    mem = {0: jsonl(d / "mem-a.jsonl"), 1: jsonl(d / "mem-b.jsonl")}
    runs = {}
    if (d / "runs.txt").exists():
        for line in open(d / "runs.txt"):
            k, _, v = line.strip().partition("=")
            if k.startswith("serve-"):
                runs[k[6:]] = v
    logs = {}
    print(f"## Memory per request, {a.date} (rank 0 = host-a, rank 1 = host-b; GB)\n")
    print(
        "| phase | request | prompt | cached | status | ttft s | tok/s | rank | A_eff before | raw before | min raw "
        "| drop | consumed | live | peak | cache before | cache max | d_active | d_cache | d_mlx | d_file | d_other | raw end | raw end+30s | prefix used/reserve |"
    )
    print("|---|---|" + "---:|" * 22 + "---|")
    for r in reqs:
        ph = r.get("phase", "")
        for rank in (0, 1):
            key = (ph, rank)
            if key not in logs:
                logs[key] = log_lines(Path(runs.get(ph, "/nonexistent")) / f"rank{rank}" / "log")
            w = rank_window(mem[rank], logs[key], r["send_ms"], r["end_ms"])
            if w is None:
                continue
            pre = "-" if w["prefix"] is None else f"{w['prefix'][0]:.2f}/{w['prefix'][1]:.2f}"
            cached = r.get("cached_tokens")
            print(
                f"| {ph} | {r['label']} | {r.get('prompt_tokens') or '-'} | {'-' if cached is None else cached} "
                f"| {r.get('status')} | {cell(r.get('ttft_s'), 1)} | {cell(r.get('decode_tok_s'), 1)} | {rank} "
                f"| {cell(w['a_eff'])} | {cell(w['raw_before'])} | {cell(w['min_raw'])} | {cell(w['drop'])} | {cell(w['consumed'])} "
                f"| {cell(w['live'])} | {cell(w['peak'])} | {cell(w['cache_before'])} | {cell(w['cache_max'])} "
                f"| {cell(w['d_active'])} | {cell(w['d_cache'])} | {cell(w['d_mlx'])} | {cell(w['d_file'])} | {cell(w['d_other'])} | {cell(w['raw_end'])} | {cell(w['raw_late'])} | {pre} |"
            )
    rows = [
        (r, rank, g)
        for r in reqs
        for rank in (0, 1)
        if (g := growth(mem[rank], logs[(r.get("phase", ""), rank)], logs[(r.get("phase", ""), 0)], r["send_ms"], r["end_ms"]))
    ]
    if rows:
        print("\n### Growth beyond the cache's refill\n")
        print("| request | cached + new | rank | limit | fall T | fall T+P/4 | refill | growth | steady | lowest avail | compressor | largest gap ms |")
        print("|---|---|" + "---:|" * 10)
        for r, rank, g in rows:
            cached, prompt = r.get("cached_tokens") or 0, r.get("prompt_tokens") or 0
            print(
                f"| {r['label']} | {cached} + {prompt - 1 - cached} | {rank} | {g['limit']:g} | {cell(g['falls'][0])} | {cell(g['falls'][1])} | {cell(g['refill'])} "
                f"| **{cell(g['growth'])}** | {cell(g['steady'])} | {cell(g['lowest'])} | {cell(g['compressor'])} | {cell(g['gap_ms'], 1)} |"
            )
        print("\nRequests sent at once share a window, so each row has the group's numbers.")
    errors = [r for r in reqs if r.get("status") != 200]
    if errors:
        print("\nRefused or failed requests:\n")
        for r in errors:
            print(
                f"- {r.get('phase', '')} {r['label']}: status {r.get('status')}, {r.get('error')}"
                f" (X-Leo-Max-Prompt-Tokens {r.get('max_prompt_tokens_header')})"
            )
    for n in (0, 1):
        for s in mem[n]:
            if s.get("event") == "floor":
                print(f"\n**Watchdog fired on rank {n}'s Mac at avail {s['avail_gb']} GB.**")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
