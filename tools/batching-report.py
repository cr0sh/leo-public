#!/usr/bin/env python3
"""Summarize batching-session.sh artifacts. Missing/incomplete evidence is a failed gate."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import re
from statistics import geometric_mean, median
import struct
import sys
import tempfile
import time


BATCHES = (1, 2, 3, 4, 6, 8)
SETS = ("code", "gsm8k", "thinking")
SWEEP = {
    "batched": [(kind, n) for kind in SETS for n in BATCHES],
    "sliced": [(kind, n) for kind in SETS for n in (2, 3, 4)],
    "default": [("mix", n) for n in (2, 4, 6)],
}
CLIENT_STEPS = {
    "batched": ("served_equals_bench", "sampled_request", "concurrent_speed", "concurrent_equals_bench", "cancel_under_load"),
    "sliced": ("sampled_request", "concurrent_speed", "concurrent_equals_bench"),
    "default": ("concurrent_speed", "preempt_under_load"),
}
# d5-vs-plain precedent, docs/design.md §1: an alternative bound to ±0.005 nats/token.
D5_INTERVALS = {"code": (-0.00036, 0.00152), "gsm8k": (0.00136, 0.00496), "primer": (0.00854, 0.01453)}
NLL_PROMPTS = {"_all": 27, "code": 12, "gsm8k": 12, "primer": 3}
# Empirical upper bound: worst of 3,051 scored steps in the two-Mac tiles B=6 run on
# these same 27 texts (2026-12-04, 256 forced tokens max/text). bench --nll-batch records
# this metric, but does not define an independent real-model logits threshold.
MAX_NLL_LOGITS_REL_L2 = 0.879518048537165
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
BAD_LOG = re.compile(r"\b(?:ERROR|FATAL)\s+[\w:-]+:|\bpanicked at\b|\bdesync\b|\[ERROR\]|^Error:", re.M | re.I)
END_FIELDS = ("id", "tokens", "digest", "mode", "batched_steps", "max_b")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def serve_keys(path, dspark_threshold, prefill_threshold="9", prefill_rows="default"):
    settings = {"dspark_batch_from": dspark_threshold, "prefill_batch_from": prefill_threshold,
                "prefill_batch_rows": prefill_rows}
    for key, value in settings.items():
        if value == "default":
            continue
        if key == "prefill_batch_rows":
            need(1 <= int(value) <= 4096, f"{key} must be in 1..=4096")
        else:
            need(int(value) >= 2, f"{key} must be at least 2")
    lines = path.read_text().splitlines(keepends=True)
    header = re.compile(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$")
    indexes = [i for i, line in enumerate(lines) if (m := header.match(line)) and m[1].strip() == "serve"]
    need(len(indexes) == 1, "expected exactly one [serve] in the config")
    start = indexes[0] + 1
    end = next((i for i in range(start, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
    names = "|".join(settings)
    key = re.compile(rf"""^\s*(?:({names})|"({names})"|'({names})')\s*=""")
    lines[start:end] = [line for line in lines[start:end] if not key.match(line)]
    if not lines[start - 1].endswith("\n"):
        lines[start - 1] += "\n"
    for name, value in reversed(list(settings.items())):
        if value != "default":
            lines.insert(start, f"{name} = {int(value)}\n")
    path.write_text("".join(lines))


def serve_overlay(path, overlay):
    """Apply bare-key assignments to [serve], without changing the controls of the sweep."""
    key = re.compile(r"^\s*([a-zA-Z0-9_-]+)\s*=\s*\S")
    updates = {}
    for line in overlay.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = key.match(line)
        need(m, "expected one bare-key [serve] assignment per overlay line")
        name = m[1]
        need(name not in {"max_sequences", "dspark_batch_from"}, f"overlay cannot change sweep setting {name}")
        need(name not in updates, f"duplicate overlay setting {name}")
        updates[name] = line.strip() + "\n"
    need(updates, "empty serve overlay")
    lines = path.read_text().splitlines(keepends=True)
    header = re.compile(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$")
    indexes = [i for i, line in enumerate(lines) if (m := header.match(line)) and m[1].strip() == "serve"]
    need(len(indexes) == 1, "expected exactly one [serve] in the config")
    start = indexes[0] + 1
    end = next((i for i in range(start, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
    keep = re.compile(r"""^\s*(?:([\w-]+)|"([\w-]+)"|'([\w-]+)')\s*=""")
    lines[start:end] = list(updates.values()) + [
        line for line in lines[start:end] if not (m := keep.match(line)) or not any(k in updates for k in m.groups())
    ]
    if not lines[start - 1].endswith("\n"):
        lines[start - 1] += "\n"
    path.write_text("".join(lines))


def quiet_config(path):
    """`[quiet] hours` and `watts` read statically from leo.toml (null when unset; no TOML parser on Python 3.9)."""
    header = re.compile(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$")
    key = re.compile(r"""^\s*(hours|watts)\s*=\s*("[^"]*"|'[^']*'|[0-9]+)\s*(?:#.*)?$""")
    out, section, seen = {"hours": None, "watts": None}, None, 0
    for line in path.read_text().splitlines():
        if m := header.match(line):
            section = m[1].strip()
            seen += section == "quiet"
        elif section == "quiet" and line.strip() and not line.lstrip().startswith("#"):
            m = key.match(line)
            need(m or not re.match(r"^\s*(?:hours|watts)\b", line), f"unreadable quiet setting: {line.strip()}")
            if m:
                out[m[1]] = m[2][1:-1] if m[2][0] in "\"'" else int(m[2])
    need(seen <= 1, "more than one [quiet] in the config")
    return out

def jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def recent_memory(session):
    # Read only the tail on the live polling path, ignoring a partial line while the sample is being written.
    latest = []
    now_ms = time.time() * 1000
    for host in ("a", "b"):
        with (session / f"mem-{host}.jsonl").open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - 4096))
            rows = []
            for line in f:
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if row["t_ms"] > now_ms - 15_000:
                    rows.append(row)
        need(rows, f"host-{host}: no recent memory sample")
        need(all(r["avail_gb"] >= 24 for r in rows), f"host-{host}: below the 24 GB floor")
        latest.append(rows[-1]["avail_gb"])
    return min(latest)

def kv(path):
    pairs = [line.split("\t", 1) for line in path.read_text().splitlines() if line]
    out = dict(pairs)
    need(len(out) == len(pairs), f"duplicate step in {path.name}")
    return out


def rank_ends(path):
    ends = {}
    bad = []
    for line in path.read_text(errors="replace").splitlines():
        line = ANSI.sub("", line)
        if BAD_LOG.search(line):
            bad.append(line)
        if "sequence ended" not in line:
            continue
        fields = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', line))
        need(all(key in fields for key in END_FIELDS), f"malformed sequence end: {path}: {line}")
        seq, tokens, digest, mode, steps, max_b = (fields[key].strip('"') for key in END_FIELDS)
        need(seq not in ends, f"duplicate sequence id {seq}: {path}")
        extra = tuple(int(fields[k]) for k in ("cycles", "batched_cycles", "max_spec_b") if k in fields)
        need(len(extra) in (0, 3), f"incomplete cycle fields: {path}")
        ends[seq] = (int(tokens), digest, mode, int(steps), int(max_b), *extra)
    return ends, bad


def rank_agreement(r0, r1):
    a, bad_a = rank_ends(r0)
    b, bad_b = rank_ends(r1)
    need(a and b, "no completed sequence digests")
    bad_ids = [i for i in a.keys() | b.keys() if a.get(i) != b.get(i)]
    need(not bad_ids, f"{len(bad_ids)} unequal/missing sequence records (first ids: {bad_ids[:8]})")
    need(not (bad_a or bad_b), f"rank error/desync lines: {len(bad_a)}/{len(bad_b)}")
    return a


def memory_min(session, host):
    values = [r["avail_gb"] for r in jsonl(session / f"mem-{host}.jsonl")]
    need(values and all(math.isfinite(x) for x in values), "missing/non-finite memory samples")
    low = min(values)
    print(f"- host-{host} minimum available: {low:.2f} GB ({len(values)} samples).")
    need(low >= 24, f"{low:.2f} GB below the 24 GB floor")


def nll_summary(path, event="nll-summary"):
    field = '"event":' + json.dumps(event)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{") and field in line]
    need(len(rows) == 1, f"wanted one NLL summary: {path}")
    return rows[0]


def positive(x):
    return isinstance(x, (float, int)) and math.isfinite(x) and x > 0


def guarded(failed, name, fn):
    try:
        return fn()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        failed.append((name, str(exc)))
        return None


def regression_gate(run_file, run):
    for rank in (0, 1):
        data = json.loads(run_file(run, rank, "regression.json").read_text())
        need(data["rank"] == rank and data["record"] is False and data["pass"] is True
             and data["cross_rank"]["all_equal"] is True, f"rank {rank}: regression failed")
    return True


def nll_gate(run_file, run, batch, failed):
    """Prints one table row per set; a set outside the ΔNLL gate goes to `failed`. Returns the sets."""
    a, b = (nll_summary(run_file(run, rank, "log")) for rank in (0, 1))
    need((a["rank"], b["rank"]) == (0, 1) and all(r["same_on_ranks"] and r["batch"] == batch for r in (a, b)) and a["sets"] == b["sets"], "NLL ranks disagree")
    need(set(a["sets"]) == set(NLL_PROMPTS), "wrong NLL sets")
    for name, r in a["sets"].items():
        delta, (lo, hi) = r["dnll"], r["dnll_ci95_tokens"]
        l, h = D5_INTERVALS.get(name, (0, 0))
        ok = (r["prompts"] == NLL_PROMPTS[name] and positive(r["tokens"]) and math.isfinite(lo) and math.isfinite(hi)
              and (abs(delta) <= 0.005 or l <= delta <= h))
        print(f"| {batch} | {name} | {r['tokens']} | {delta:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {'PASS' if ok else 'FAIL'} |")
        if not ok:
            failed.append((f"NLL B={batch}/{name}", "outside the ΔNLL gate or wrong input count"))
    return a["sets"]


def logits_gate(run_file, run, batch, summary):
    traces = []
    for rank in (0, 1):
        rows = jsonl(run_file(run, rank, "nll.jsonl"))
        need(len(rows) == summary["_all"]["prompts"], f"rank {rank}: missing logits rows or wrong input count")
        trace, counts = {}, Counter()
        for row in rows:
            key = row["set"], row["id"]
            need(key not in trace and row["rank"] == rank, f"rank {rank} {key}: duplicate or mislabeled logits row")
            values = row.get("logits_rel_l2")
            need(isinstance(values, list) and len(values) == row["tokens"] and values,
                 f"rank {rank} {key}: missing logits relative L2 samples")
            need(all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in values),
                 f"rank {rank} {key}: invalid logits relative L2")
            trace[key] = values
            counts[row["set"]] += len(values)
        need(set(counts) == summary.keys() - {"_all"} and sum(counts.values()) == summary["_all"]["tokens"]
             and all(n == summary[k]["tokens"] for k, n in counts.items()), f"rank {rank}: logits token counts differ from summary")
        traces.append(trace)
    worst = max(x for trace in traces for values in trace.values() for x in values)
    print(f"\nNLL B={batch}: max logits relative L2 {worst:.9g}; recorded B=6 envelope {MAX_NLL_LOGITS_REL_L2:.9g}.")
    need(worst <= MAX_NLL_LOGITS_REL_L2, "above the recorded logits envelope")
    need(traces[0] == traces[1], "logits traces differ across ranks")


def probe_rows(run_file, run, batches, collectives=("tp",)):
    """Rank 0's `probe batch` rows, after checking both ranks ran every case and agree on every TP step digest."""
    a, b = (jsonl(run_file(run, rank, "probe-batch.jsonl")) for rank in (0, 1))
    cases = {(n, c) for n in batches for c in collectives}
    for rows in (a, b):
        need(len(rows) == len(cases) and {(r["batch"], r.get("collective", "tp")) for r in rows} == cases, "probe batch sizes incomplete")
    tp = [{r["batch"]: r["step_digests"] for r in rows if r.get("collective", "tp") == "tp"} for rows in (a, b)]
    need(tp[0] == tp[1], "probe digests differ")
    for r in a:
        need(positive(r["per_stream_tok_s"]) and positive(r["wall_p50_ms"]) and r["step_digests"], "incomplete probe output")
    return a


def speed_summary(rows, kind, n, arrivals="closed"):
    """The one `concurrent_speed` summary of this cell, with every request answered and timed."""
    matches = [r for r in rows if r["event"] == "concurrent-speed-summary"
               and (r["set"], r["streams"], r.get("arrivals", "closed")) == (kind, n, arrivals)]
    need(len(matches) == 1, "missing or duplicate summary")
    r = matches[0]
    requests = max(6, 2 * n)
    if arrivals == "burst":
        requests = ((requests + n - 1) // n) * n
    need(r["failed"] == 0 and r["requests"] == requests, "failed/missing requests")
    need(all(positive(x) for x in (r["ttft_ms_median"], r["ttft_ms_max"], r["speed"]["tok_s_p50"], r["aggregate_tok_s"])),
         "missing timing measurements")
    return r


def last_event(path, event):
    """The last schema-1 `event` record among a launch's or a leoctl command's output lines."""
    found = None
    for line in ANSI.sub("", path.read_text(errors="replace")).splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("schema") == 1 and row.get("event") == event:
            found = row
    need(found is not None, f"no {event} record in {path.name}")
    return found


def quiet_setup(row):
    """What a quiet status says about the setup (not the moment): schedule, zone and the override as written."""
    ov = row.get("override")
    return {"hours": row.get("hours"), "watts": row.get("watts"), "tz": row.get("tz"),
            "override": ov and {k: ov.get(k) for k in ("mode", "watts", "until", "set_at")}}


DSPARK_SPEED = {"spec": BATCHES, "plain": (2, 3, 4, 6, 8), "sliced": (2, 3, 4, 6, 8),
                "repeat": (2, 4, 6), "trace": (2, 6)}


ARRIVAL_BATCHES = (2, 4, 6, 8)
# 2026-12-05 traced steady-state cycle rates at B=6 (docs/ops.md, "Batched DSpark serving").
STEADY_B6 = {"code": 59.5, "gsm8k": 49.9, "thinking": 43.3}


def arrival_metrics(rows, kind, batch, arrivals, archived=False):
    summary = speed_summary(rows, kind, batch, arrivals)
    p50 = summary.get("ttft_ms_p50", summary["ttft_ms_median"])
    p90 = summary.get("ttft_ms_p90")
    if archived and p90 is None:
        # Older clients recorded individual TTFTs but only the median and max in the summary.
        requests = [r for r in rows if r["event"] == "concurrent-speed"
                    and (r["set"], r["streams"], r.get("arrivals", "closed")) == (kind, batch, arrivals)]
        ttfts = [r.get("ttft_ms") for r in requests]
        need(len(requests) == summary["requests"] and {r["index"] for r in requests} == set(range(len(requests)))
             and all(positive(t) for t in ttfts), "missing/invalid archived request TTFTs")
        ttfts.sort()
        need(math.isclose(p50, median(ttfts)) and math.isclose(summary["ttft_ms_max"], ttfts[-1]),
             "archived TTFT samples disagree with summary")
        i = 0.9 * (len(ttfts) - 1)
        lo, hi = ttfts[math.floor(i)], ttfts[math.ceil(i)]
        p90 = lo + (hi - lo) * (i % 1)
    p50_rate, pooled = summary["speed"]["tok_s_p50"], summary["speed"]["tok_s_pooled"]
    need(positive(p50) and positive(p90) and p50 <= p90 <= summary["ttft_ms_max"] and positive(pooled),
         "missing/invalid p50/p90 or pooled timing")
    return p50_rate, pooled, p50, p90, summary["aggregate_tok_s"]


def arrival_table(session, gate, sweep, batched_prefill, reference):
    files = []
    if batched_prefill:
        files.extend(("baseline", arrivals, f"A1-{arrivals}") for arrivals in ("closed", "burst"))
    files.append(("spec", "closed", "spec"))
    if sweep:
        files.append(("spec", "burst", "spec-burst"))
    if batched_prefill:
        files.extend(("batched-prefill", arrivals, f"batched-prefill-{arrivals}") for arrivals in ("closed", "burst"))
    clients = [(arm, arrivals, gate(f"{source} arrivals", lambda: jsonl(session / f"client-{source}.jsonl")))
               for arm, arrivals, source in files]
    if reference:
        clients.insert(0, ("archived", "closed", gate("archived client", lambda: jsonl(reference))))
    print("\n### Arrival sweep\n")
    print("Archived measurements are historical closed-loop observations, not an A/B arm.")
    print("Gap = 2026-12-05 steady cycle rate minus served p50 at B=6 (tok/s/stream); "
          "GSM8K and thinking steady rates are lower bounds. Other widths have no measured steady reference.")
    print("Target at B=6: 80 tok/s/stream, 480 aggregate. Aggregate includes TTFT and burst round tails.\n")
    print("| Set | B | Arrivals | Arm | p50 tok/s/stream | pooled tok/s/stream | TTFT p50 ms | TTFT p90 ms | Aggregate tok/s | Gap to steady |")
    print("|---|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for kind in SETS:
        for batch in ARRIVAL_BATCHES:
            for arrivals in ("closed", "burst"):
                for arm, mode, rows in clients:
                    if mode != arrivals or rows is None:
                        continue
                    if arm == "archived" and not any(
                        r["event"] == "concurrent-speed-summary" and (r["set"], r["streams"], r.get("arrivals", "closed"))
                        == (kind, batch, arrivals) for r in rows
                    ):
                        continue
                    point = gate(f"{arm}/{kind} B={batch}/{arrivals}", lambda: arrival_metrics(
                        rows, kind, batch, arrivals, archived=arm == "archived" or not sweep
                    ))
                    if point:
                        p50, pooled, ttft50, ttft90, total = point
                        gap = f"{STEADY_B6[kind] - p50:+.1f}" if batch == 6 else "—"
                        print(f"| {kind} | {batch} | {arrivals} | {arm} | {p50:.1f} | {pooled:.1f} | {ttft50:.1f} | {ttft90:.1f} | {total:.1f} | {gap} |")


def dspark_report(session, reference=None):
    """Report the three serving regimes. Missing evidence is always a failure."""
    failed = []
    def gate(name, fn):
        return guarded(failed, name, fn)
    print("# Batched DSpark\n")
    results = gate("steps", lambda: kv(session / "results.tsv")) or {}
    runs = gate("runs", lambda: kv(session / "runs.tsv")) or {}
    required = ["sync-batched", "sync-B", "sync-A2", "sync-restore", "quiet-before", "quiet-B", "quiet-A2", "quiet-after",
                "A1-bench", "A2-bench", "B-bench", "B-work", "B-regression", "B-nll-8", "B-nll-4", "B-nll-ragged", "B-nll-uniform",
                "B-probe-batch", "B-probe-verify", "B-probe-draft", "B-probe-stages", "B-probe-moe", "A1-concurrent_speed", "A2-concurrent_speed",
                "spec-served_equals_bench", "spec-sampled_request", "spec-concurrent_equals_bench", "spec-cancel_under_load",
                "sliced-concurrent_equals_bench", "spec-staggered_join", "shipped-staggered_join", "shipped-preempt_under_load", "shipped-concurrent_speed"]
    required += [f"sync-{p}" for p in ("spec", "plain", "sliced", "repeat", "trace", "shipped")]
    required += [f"{p}-concurrent_speed" for p in DSPARK_SPEED]
    sweep = results.get("arrival-sweep") == "0"
    batched_prefill = results.get("batched-prefill-arm") == "0"
    if sweep:
        required.append("spec-burst-concurrent_speed")
        required += [f"{p}-warm-concurrent_speed" for p in ("A1", "B", *DSPARK_SPEED, "shipped", "A2")]
    if batched_prefill:
        required += [f"{p}-{mode}-concurrent_speed" for p in ("A1", "batched-prefill") for mode in ("closed", "burst")]
        required += ["batched-prefill-warm-concurrent_speed", "sync-batched-prefill"]
    for name in required:
        if results.get(name) != "0":
            failed.append((name, f"exit status {results.get(name, 'missing')}"))
    def run_file(run, rank, file):
        return Path(runs[run]) / f"rank{rank}" / file
    def all_logs():
        required_runs = ("A1-bench", "A2-bench", "B-bench", "B-work", "B-regression", "B-nll-8", "B-nll-4", "B-nll-ragged", "B-nll-uniform", "B-probe-batch", "B-probe-verify", "B-probe-draft", "B-probe-stages", "B-probe-moe")
        for run in required_runs:
            for rank in (0, 1):
                log = ANSI.sub("", run_file(run, rank, "log").read_text(errors="replace"))
                need(not BAD_LOG.search(log), f"{run} rank {rank}: error/desync line")
    gate("non-serving rank logs", all_logs)
    def refs():
        for file in ("identity-leo@d5.json", "regression-prompts-leo@d5.json"):
            data = [json.loads(run_file(arm, rank, file).read_text()) for arm in ("A1-bench", "B-bench", "A2-bench") for rank in (0, 1)]
            prompts = [[(p["prompt"], p["tokens"], p["logprob_hex"], p["logprob_raw_hex"]) for p in x["prompts"]] for x in data]
            need(prompts[0] and all(x == prompts[0] for x in prompts), f"{file}: baseline/candidate/rank bits differ")
    gate("B=1 bench bits", refs)
    gate("regression", lambda: regression_gate(run_file, "B-regression"))
    def nll(name, batch, verify):
        a, b = (nll_summary(run_file(name, r, "log")) for r in (0, 1))
        need((a["rank"], b["rank"]) == (0, 1) and all(x["same_on_ranks"] and x["batch"] == batch for x in (a, b)) and a["sets"] == b["sets"], "NLL rank mismatch")
        need(set(a["sets"]) == set(NLL_PROMPTS), "NLL sets missing")
        if verify is not None:
            need(a.get("verify_rows") == verify and b.get("verify_rows") == verify, "wrong verify rows")
        for kind, row in a["sets"].items():
            # The three frozen 'primer' NLL prompts form a 3-row batch whatever B is, in batched decode: their ΔNLL belongs to
            # the d5 interval of docs/design.md section 1 ([+0.00854, +0.01453]), not the ±0.005 gate.
            primer_decode = kind == "primer" and verify is None
            lo, hi = (0.00854, 0.01453) if primer_decode else (-.005, .005)
            need(row["prompts"] == NLL_PROMPTS[kind] and positive(row["tokens"]) and math.isfinite(row["dnll"]) and lo <= row["dnll"] <= hi,
                 f"{kind}: ΔNLL outside [{lo}, {hi}]")
    for name, batch, rows in (("B-nll-8", 8, None), ("B-nll-4", 4, None), ("B-nll-ragged", 6, [6, 5, 5, 4, 3, 2]), ("B-nll-uniform", 6, [5])):
        gate(name, lambda name=name, batch=batch, rows=rows: nll(name, batch, rows))
    def events(phase, event):
        return [r for r in jsonl(session / f"client-{phase}.jsonl") if r.get("event") == event]
    def passing(phase, event):
        rows = events(phase, event)
        need(rows and all(x.get("pass") is True for x in rows), f"missing or failed {event}")
    for phase, event in (("spec", "identity"), ("spec", "concurrent-identity"), ("sliced", "concurrent-identity"), ("spec", "cancel-under-load"), ("shipped", "preempt-under-load")):
        gate(f"{phase} {event}", lambda phase=phase, event=event: passing(phase, event))
    def exact_sliced():
        rows = events("sliced", "concurrent-identity")
        need(rows and all(r.get("exact") is True and r.get("streams") == 4 for r in rows), "missing exact B=4 evidence")
    gate("sliced exact B=4", exact_sliced)
    gate("sampled determinism", lambda: need(any(r.get("same") is True for r in events("spec", "sampled-twice")), "missing sampled same-seed check"))
    ends = {}
    phases = ("A1", "spec", "plain", "sliced", "repeat", "trace", "shipped", "A2")
    for phase in phases + (("batched-prefill",) if batched_prefill else ()):
        ends[phase] = gate(f"{phase} rank digests", lambda phase=phase: rank_agreement(run_file(f"serve-{phase}", 0, "log"), run_file(f"serve-{phase}", 1, "log"))) or {}
    def join():
        rows = events("spec", "staggered-join")
        need(len(rows) == 4 and {r["stream"] for r in rows} == set(range(4)), "missing join responses")
        early = [r for r in rows if r["early"]]
        late = [r for r in rows if not r["early"]]
        need(len(early) == len(late) == 2 and all(r["prefix_before_join"] >= 12 for r in early)
             and max(r["first_ms"] for r in early) <= min(r["sent_ms"] for r in late)
             and min(r["ended_ms"] for r in early) >= max(r["first_ms"] for r in late), "join waves did not overlap")
        need(all(str(r["request_id"]) in ends["spec"] and ends["spec"][str(r["request_id"])][2] == "dspark" and len(ends["spec"][str(r["request_id"])]) == 8 and ends["spec"][str(r["request_id"])][6] > 0 for r in rows), "join did not run batched speculative cycles")
    gate("staggered join", join)
    def shipped_policy():
        rows = events("shipped", "staggered-join")
        need(len(rows) == 4 and all(str(r["request_id"]) in ends["shipped"] for r in rows), "missing shipped staggered responses")
        need(all(ends["shipped"][str(r["request_id"])][2] == "dspark" for r in rows), "a shipped staggered request did not decode with DSpark")
    gate("shipped policy", shipped_policy)
    def quiet():
        rows = [last_event(session / f"{p}.out", "quiet_status") for p in ("quiet-before", "quiet-B", "quiet-A2", "quiet-after")]
        need(all(x.get("throttle") == "none" and quiet_setup(x) == quiet_setup(rows[0]) for x in rows), "quiet setup changed or throttle active")
    gate("quiet setup", quiet)
    def launch_throttle():
        need(runs, "no launches")
        for run in runs:
            event = last_event(session / f"{run}.jsonl", "started")
            need(event.get("throttle") == "none", f"{run}: launch was throttled")
    gate("launch throttle", launch_throttle)
    for host in ("a", "b"):
        gate(f"memory {host}", lambda host=host: memory_min(session, host))
    gate("build provenance", lambda: need((session / "builds.txt").stat().st_size > 0 and (session / "bins.tsv").stat().st_size > 0, "missing build evidence"))
    print("\n| Regime | Set | B | Requests | TTFT p50/max ms | tok/s per stream | aggregate tok/s |")
    print("|---|---|---:|---:|---:|---:|---:|")
    measurements = {}
    for phase, batches in DSPARK_SPEED.items():
        kinds = ("code",) if phase == "trace" else SETS
        for kind in kinds:
            for batch in batches:
                def timing():
                    return speed_summary(jsonl(session / f"client-{phase}.jsonl"), kind, batch)
                x = gate(f"{phase} {kind} B={batch}", timing)
                if x:
                    measurements[phase, kind, batch] = x["speed"]["tok_s_p50"]
                    print(f"| {phase} | {kind} | {batch} | {x['requests']} | {x['ttft_ms_median']:.1f}/{x['ttft_ms_max']:.1f} | {x['speed']['tok_s_p50']:.1f} | {x['aggregate_tok_s']:.1f} |")
    for arm in ("A1", "A2"):
        x = gate(f"{arm} B=1 timing", lambda arm=arm: speed_summary(jsonl(session / f"client-{arm}.jsonl"), "code", 1))
        if x:
            print(f"| baseline {arm} | code | 1 | {x['requests']} | {x['ttft_ms_median']:.1f}/{x['ttft_ms_max']:.1f} | {x['speed']['tok_s_p50']:.1f} | {x['aggregate_tok_s']:.1f} |")
    if sweep or reference:
        arrival_table(session, gate, sweep, batched_prefill, reference)
    print("\nRepeat spread (spec first/repeat tok/s per stream):")
    for kind in SETS:
        for batch in (2, 4, 6):
            if ("spec", kind, batch) in measurements and ("repeat", kind, batch) in measurements:
                print(f"- {kind} B={batch}: {measurements['spec', kind, batch]:.1f} / {measurements['repeat', kind, batch]:.1f}.")
    print("\nB=6 projections (estimated): code 44–52, GSM8K 41–45, thinking 29–32 tok/s/stream; target 80 per stream, 480 aggregate.")
    for other in ("sliced", "plain"):
        winners = []
        for batch in BATCHES[1:]:
            if all((p, k, batch) in measurements for p in ("spec", other) for k in SETS):
                ratio = geometric_mean(measurements["spec", k, batch] / measurements[other, k, batch] for k in SETS)
                print(f"- B={batch}, spec/{other} geometric mean: {ratio:.3f}.")
                if (other == "sliced" and ratio >= 1) or (other == "plain" and ratio <= 1):
                    winners.append(batch)
        print(f"- {'Batched DSpark over sliced' if other == 'sliced' else 'Plain over batched DSpark'} crossover: {min(winners) if winners else 'not observed in measured range'}.")
    def cycle_table(phase):
        # Each `dspark_request` line carries the engine's request id (the `id` of `sequence ended`).
        traces = {}
        for raw in ANSI.sub("", run_file(f"serve-{phase}", 0, "log").read_text(errors="replace")).splitlines():
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("event") == "dspark_request":
                rid = str(row.get("id", ""))
                need(rid not in ("", "0"), "a dspark_request line without a request id")
                need(rid not in traces, f"duplicate request trace for {rid}")
                traces[rid] = row["trace"]
        clients = events(phase, "concurrent-speed")
        for kind in (("code",) if phase == "trace" else SETS):
            for batch in DSPARK_SPEED[phase]:
                rows = [r for r in clients if r.get("set") == kind and r.get("streams") == batch]
                if phase == "plain":
                    continue
                cycles = []
                for row in rows:
                    rid = row.get("response_id") or ""
                    rid = rid.removeprefix("chatcmpl-").removeprefix("cmpl-")
                    need(rid in traces, f"{phase} {kind} B={batch}: no linked cycle trace for {rid}")
                    cycles.extend(traces[rid])
                need(cycles and all(len(c) >= 8 for c in cycles), "missing batched cycle fields")
                tau = sum(c[2] + 1 for c in cycles) / len(cycles)
                rows_mean = sum(c[4] for c in cycles) / len(cycles)
                depth_one = sum(c[0] == 1 for c in cycles) / len(cycles)
                print(f"- {phase} {kind} B={batch}: τ={tau:.3f}, total rows/cycle={rows_mean:.2f}, depth-1 share={depth_one:.1%} (request-weighted).")
    print("\n### Cycle trace (per-request observations)\n")
    for phase in ("spec", "sliced", "repeat", "trace"):
        gate(f"{phase} cycle attribution", lambda phase=phase: cycle_table(phase))
    def cycle_split():
        phases = ("begin", "verify", "prepare", "read", "settle", "draft", "finish")
        timeline = jsonl(run_file("serve-trace", 0, "serve-timeline.jsonl"))
        index = {}
        for row in timeline:
            if row.get("name", "").startswith("serve_spec_"):
                index.setdefault(row["id"], {})[row["name"]] = row
        verify = jsonl(run_file("B-probe-verify", 0, "probe-verify-batch.jsonl"))
        draft = jsonl(run_file("B-probe-draft", 0, "probe-draft.jsonl"))
        for file in ("probe-stages.jsonl", "probe-moe.jsonl"):
            run = "B-probe-stages" if file == "probe-stages.jsonl" else "B-probe-moe"
            rows = jsonl(run_file(run, 0, file))
            need(rows, f"empty {file}")
            print(f"- {file}: {len(rows)} measured cases.")
            for row in rows:
                if file == "probe-stages.jsonl" and row.get("rows") in (10, 30) and row.get("collective") == "tp" and positive(row.get("wall_p50_ms")):
                    print(f"  - rows={row['rows']} stage={row['stage']} kernel={row.get('kernels')}: {row['wall_p50_ms']:.3f} ms.")
                if file == "probe-moe.jsonl" and row.get("set") in ("v2x5", "v6x5") and positive(row.get("ms_per_layer_p50")):
                    print(f"  - {row['set']} MoE {row['path']}: {row['ms_per_layer_p50']:.3f} ms/layer.")
        for row in verify:
            if row.get("part") in ("trunk", "head", "core", "window", "attn", "index") and row.get("collective") == "tp" and row.get("rows") in ([5] * 2, [5] * 6) and positive(row.get("wall_p50_ms")):
                print(f"- Verify B={row['streams']} {row['part']}: {row['wall_p50_ms']:.3f} ms (parts overlap; do not sum).")
        print("\n| Actual batch | cycles | served span ms | " + " | ".join(phases) + " | residual ms | verify TP−identity ms | draft TP−identity ms |")
        print("|---:|---:|---:|" + "---:|" * (len(phases) + 3))
        for batch in (2, 6):
            samples = []
            for tick in index.values():
                span = tick.get("serve_spec_batch")
                keys = ["serve_spec_model_" + p for p in phases]
                if not span or span["bytes"] != batch:
                    continue
                need(all(k in tick for k in keys), f"B={batch}: incomplete phase timing")
                times = [tick[k]["aux"] / 1000 for k in keys]
                total = (span["end_ns"] - span["start_ns"]) / 1e6
                need(total >= 0 and all(x >= 0 for x in times), "invalid timeline duration")
                samples.append((total, times, total - sum(times)))
            need(samples, f"no traced cycles of actual width {batch}")
            def delta(rows, pred):
                found = {r["collective"]: r["wall_p50_ms"] for r in rows if pred(r)}
                need(set(found) == {"tp", "identity"} and all(positive(x) for x in found.values()), "missing TP/identity probe pair")
                return found["tp"] - found["identity"]
            vd = delta(verify, lambda r: r.get("streams") == batch and r.get("rows") == [5] * batch and r.get("part") == "all" and r.get("accepted") == "all")
            dd = delta(draft, lambda r: r.get("streams") == batch and r.get("path") == "after-read" and r.get("mode") == "batched")
            med = [median(x[1][i] for x in samples) for i in range(len(phases))]
            print(f"| {batch} | {len(samples)} | {median(x[0] for x in samples):.2f} | " + " | ".join(f"{x:.2f}" for x in med) + f" | {median(x[2] for x in samples):.2f} | {vd:+.2f} | {dd:+.2f} |")
        print("\nPhase spans are host-wall instrumentation; residual is span minus those phases. Probe TP−identity is a diagnostic, not an additive decomposition.")
    gate("cycle split", cycle_split)
    print("\n" + ("**PASS**" if not failed else "**FAIL**: " + "; ".join(f"{n}: {v}" for n, v in failed)))
    return bool(failed)


COMPARE_BATCHES = (1, 2, 4, 6, 8)
# Client run -> stream counts of the code set: full length untraced, capped at SHORT_CAP untraced and traced.
COMPARE_SPEED = {"long": (1, 2, 4, 6, 8), "short": (4, 6), "trace": (4, 6)}
SHORT_CAP = 48
FULL_ARM = ("bench-plain", "probe", "probe-trace", "stages", "identity-served_equals_bench",
            "long-concurrent_speed", "short-concurrent_speed", "trace-concurrent_speed")
REPEAT_ARM = ("probe", "long-concurrent_speed", "short-concurrent_speed")


def compare_report(session):
    failed = []

    def gate(name, fn):
        return guarded(failed, name, fn)

    print("# Batched decode A/B comparison\n")
    steps = session / "steps.txt"
    if steps.exists() and (lines := steps.read_text().splitlines()):
        print(f"Session date: {lines[0].split()[0][:10]} (UTC).\n")
    print("A is the baseline build, B the candidate, A2 the baseline again (noise and drift).")
    print("Each arm ran at max_sequences=8 (raised from the shipped cap of 4), with plain decode, the same code prompts")
    print("(HumanEval + MBPP), probe steps, client executable and order. Timings are diagnostics; the gates are")
    print("exactness, rank agreement, trace neutrality, the quiet setup and memory.\n")

    results = gate("command status", lambda: kv(session / "results.tsv")) or {}
    runs = gate("run directories", lambda: kv(session / "runs.tsv")) or {}
    arms = ["A", "B"] + (["A2"] if "sync-A2" in results else [])
    required = ["sync-batched", "quiet-before", "port-remote", "sync-B", "quiet-B", "B-regression", "B-nll-8", "B-nll-4",
                "sync-restore", "quiet-after"]
    required += [f"sha-{where}-{name}" for where in ("local", "remote") for name in ("workloads", "batch-nll")]
    required += [f"{arm}-{step}" for arm in ("A", "B") for step in FULL_ARM]
    if "A2" in arms:
        required += ["quiet-A2"] + [f"A2-{step}" for step in REPEAT_ARM]
    else:
        print("The A repeat did not run (time budget).\n")
    for name in required:
        if results.get(name) != "0":
            failed.append((name, f"exit status {results.get(name, 'missing')}"))

    def run_file(run, rank, file):
        return Path(runs[run]) / f"rank{rank}" / file

    def binaries():
        bins = {(arm, name): sha for arm, name, sha in (line.split("\t") for line in (session / "bins.tsv").read_text().splitlines() if line)}
        names = ("leoctl", "leo-rank", "leo-shmd")
        print("| Binary (sha256) | A | B |\n|---|---|---|")
        for name in names:
            print(f"| {name} | {bins['A', name][:12]} | {bins['B', name][:12]} |")
        print(f"\nClient test executable (both arms): {bins['test', 'http_e2e'][:12]}.")
        if all(bins["A", name] == bins["B", name] for name in names):
            print("**Note**: A and B are the same build (an A/A run).")

    gate("binaries", binaries)

    print("\n## Exactness (candidate B)\n")
    print(f"Regression gate on both ranks: {'PASS' if gate('B regression', lambda: regression_gate(run_file, 'B-regression')) else 'FAIL'}.")
    print("\n| NLL batch | Set | Scored tokens | ΔNLL (nats/token) | 95% paired CI | Gate |")
    print("|---:|---|---:|---:|---:|---|")
    for batch in (8, 4):
        summary = gate(f"B NLL B={batch}", lambda: nll_gate(run_file, f"B-nll-{batch}", batch, failed))
        if summary:
            gate(f"B NLL B={batch} logits", lambda: logits_gate(run_file, f"B-nll-{batch}", batch, summary))

    print()
    for arm in ("A", "B"):
        def served():
            rows = [r for r in jsonl(session / f"client-{arm}-identity.jsonl") if r["event"] == "identity"]
            need(rows and all(r["pass"] and r["config"] == "leo" for r in rows), "missing or failed identity records")
            return rows
        rows = gate(f"{arm} B=1 served == bench", served)
        print(f"- {arm}: B=1 served == bench (plain `leo` references, identity and regression prompts, streamed and full): "
              + (f"PASS ({len(rows)} checks)." if rows else "FAIL."))

    def references():
        def key(arm, file):
            data = json.loads(run_file(f"{arm}-bench-plain", 0, file).read_text())
            return {p["prompt"]: (p["tokens"], p["logprob_hex"], p["logprob_raw_hex"]) for p in data["prompts"]}
        for file in ("identity-leo.json", "regression-prompts-leo.json"):
            a, b = key("A", file), key("B", file)
            need(a and a.keys() == b.keys(), f"{file}: prompts differ between arms")
            diff = sorted(p for p in a if a[p] != b[p])
            print(f"- {file}: B's plain bench {'is bit-equal to A' if not diff else 'differs from A in ' + ', '.join(diff)} (diagnostic).")

    gate("plain references", references)

    print("\n## Decode-only probe (`probe batch`, code prompts, untraced)\n")
    probes = {}
    for arm in arms:
        rows = gate(f"{arm} probe", lambda: probe_rows(run_file, f"{arm}-probe", COMPARE_BATCHES))
        if rows:
            probes[arm] = {r["batch"]: r for r in rows}
    shown = " / ".join(arms)
    print(f"| B | Step p50 (ms) {shown} | tok/s/stream {shown} | Aggregate tok/s {shown} | B/A aggregate | B digests vs A |")
    print("|---:|---:|---:|---:|---:|---|")

    def cells(field, batch, fmt):
        return " / ".join(format(probes[arm][batch][field], fmt) if arm in probes else "—" for arm in arms)

    for n in COMPARE_BATCHES:
        ratio = same = "—"
        if "A" in probes and "B" in probes:
            a, b = probes["A"][n], probes["B"][n]
            ratio = f"{b['aggregate_tok_s'] / a['aggregate_tok_s']:.3f}"
            same = "equal" if a["step_digests"] == b["step_digests"] else "differ"
        print(f"| {n} | {cells('wall_p50_ms', n, '.2f')} | {cells('per_stream_tok_s', n, '.1f')} | {cells('aggregate_tok_s', n, '.1f')} | {ratio} | {same} |")
    if "A" in probes and "A2" in probes:
        gate("A repeat probe digests", lambda: need(all(probes["A"][n]["step_digests"] == probes["A2"][n]["step_digests"] for n in COMPARE_BATCHES),
                                                     "the A repeat's step digests differ from A's"))

    print("\n### Traced B=4 probe (capture on; `tp` and `identity` collectives)\n")
    print("| Arm | Untraced tp p50 (ms) | Traced tp p50 (ms) | Traced identity p50 (ms) | tp − identity (ms) |")
    print("|---|---:|---:|---:|---:|")
    for arm in ("A", "B"):
        def traced():
            # probe batch always records the B=1 baseline, even with --batch 4.
            rows = probe_rows(run_file, f"{arm}-probe-trace", (1, 4), ("tp", "identity"))
            tp, ident = (next(r for r in rows if r["batch"] == 4 and r["collective"] == c) for c in ("tp", "identity"))
            base = probes[arm][4]
            need(tp["step_digests"] == base["step_digests"], "trace capture changed the B=4 step digests")
            for rank in (0, 1):
                for file in ("native-timeline.jsonl", "probe-timeline.jsonl"):
                    need(run_file(f"{arm}-probe-trace", rank, file).stat().st_size > 0, f"rank {rank}: empty {file}")
            print(f"| {arm} | {base['wall_p50_ms']:.2f} | {tp['wall_p50_ms']:.2f} | {ident['wall_p50_ms']:.2f} | {tp['wall_p50_ms'] - ident['wall_p50_ms']:+.2f} |")
        gate(f"{arm} traced probe", traced)

    print(f"\n## HTTP serving (`concurrent_speed`, code set; short and trace runs capped at {SHORT_CAP} tokens)\n")
    print(f"| Run | Streams | TTFT p50 (ms) {shown} | tok/s/stream p50 {shown} | Aggregate tok/s {shown} | B/A aggregate |")
    print("|---|---:|---:|---:|---:|---:|")
    for kind, streams in COMPARE_SPEED.items():
        present = [arm for arm in arms if arm != "A2" or kind != "trace"]
        rows = {arm: gate(f"{arm} {kind} client records", lambda: jsonl(session / f"client-{arm}-{kind}.jsonl")) or [] for arm in present}
        for n in streams:
            got = {}
            for arm in present:
                def timing():
                    r = speed_summary(rows[arm], "code", n)
                    if kind != "long":
                        answers = [x for x in rows[arm] if x["event"] == "concurrent-speed" and x["streams"] == n]
                        need(len(answers) == r["requests"] and all(0 < x["tokens"] <= SHORT_CAP for x in answers),
                             f"answers missing or above the {SHORT_CAP}-token cap")
                    return r
                if (r := gate(f"{arm} {kind} S={n} timing", timing)) is not None:
                    got[arm] = r

            def col(get, fmt):
                return " / ".join(format(get(got[arm]), fmt) if arm in got else "—" for arm in arms)

            ratio = f"{got['B']['aggregate_tok_s'] / got['A']['aggregate_tok_s']:.3f}" if "A" in got and "B" in got else "—"
            print(f"| {kind} | {n} | {col(lambda r: r['ttft_ms_median'], '.0f')} | {col(lambda r: r['speed']['tok_s_p50'], '.1f')} "
                  f"| {col(lambda r: r['aggregate_tok_s'], '.1f')} | {ratio} |")

    print("\n## Rank agreement and launches\n")
    serves = [(arm, serve) for arm in arms for serve in (("plain", "trace") if arm != "A2" else ("plain",))]
    for arm, serve in serves:
        def rank_check():
            r0, r1 = (run_file(f"serve-{arm}-{serve}", rank, "log") for rank in (0, 1))
            ends = rank_agreement(r0, r1)
            admission = re.search(r"\badmission\b.*\bmax_sequences=(\d+)\b", ANSI.sub("", r0.read_text(errors="replace")))
            need(admission and int(admission[1]) == 8, "launch did not report max_sequences=8")
            need(all(row[2] == "plain" for row in ends.values()), "a sequence did not decode plain")
            need(any(row[3] > 0 and row[4] >= 4 for row in ends.values()), "no batched ticks of four or more rows")
            if serve == "trace":
                for rank in (0, 1):
                    need(run_file(f"serve-{arm}-{serve}", rank, "serve-timeline.jsonl").stat().st_size > 0, f"rank {rank}: empty serve-timeline.jsonl")
            widths = Counter(row[4] for row in ends.values())
            print(f"- {arm} {serve}: {len(ends)} equal sequence records (tokens, digest, mode, width), zero error/desync lines. "
                  f"Max-B histogram: {dict(sorted(widths.items()))}.")
        gate(f"{arm} {serve} rank agreement", rank_check)

    def throttles():
        for key in runs:
            started = last_event(session / f"{key}.jsonl", "started")
            need(started.get("throttle") == "none", f"{key}: launched with throttle {started.get('throttle')}")
        print(f"- All {len(runs)} launches started unthrottled.")

    gate("launch throttle", throttles)

    def quiet():
        names = ["quiet-before"] + [f"quiet-{arm}" for arm in arms if arm != "A"] + ["quiet-after"]
        rows = {name: last_event(session / f"{name}.out", "quiet_status") for name in names}
        for name, row in rows.items():
            need(row.get("throttle") == "none", f"{name}: throttle {row.get('throttle')}")
            need(quiet_setup(row) == quiet_setup(rows["quiet-before"]), f"{name}: the quiet setup differs from the one before the session")
        s = quiet_setup(rows["quiet-before"])
        print(f"- Quiet: throttle none at {', '.join(names)}; setup unchanged (hours {s['hours']}, watts {s['watts']}, "
              f"override {s['override'] and s['override']['mode']}).")

    gate("quiet setup", quiet)

    traced = [key for key in runs if key.endswith("-probe-trace") or (key.startswith("serve-") and key.endswith("-trace"))]
    if traced:
        print("\nTimelines: `python3 tools/timeline-report.py --rank0 R/rank0 --rank1 R/rank1 --out <session>/timeline-<run>`, R the run dir")
        print("(`<state>/runs/<name>`):\n")
        for key in traced:
            print(f"- {key}: `{Path(runs[key]).name}`")

    print("\n## Memory and gates\n")
    for host in ("a", "b"):
        gate(f"host-{host} memory", lambda: memory_min(session, host))
    if failed:
        print("\n**FAIL**\n")
        for name, reason in failed:
            print(f"- {name}: {reason}")
    else:
        print("\n**PASS**: candidate exactness, rank agreement, trace neutrality, quiet setup and memory gates. Timings are diagnostic.")
    return bool(failed)

def report(session):
    failed = []

    def gate(name, fn):
        return guarded(failed, name, fn)

    print("# Batched serving sweep\n")
    steps = session / "steps.txt"
    if steps.exists() and (lines := steps.read_text().splitlines()):
        print(f"Session date: {lines[0].split()[0][:10]} (UTC).\n")
    print("Closed-loop HTTP, streamed with logprobs. TTFT is send to first token; per-stream tok/s is the")
    print("median of `(n−1)/(last−first)`; aggregate is all completion tokens / first-send to last-end wall time.")
    print("The goal is 80 × 6 = 480 aggregate tok/s. The B=6 plain-decode roofline is an **estimate**:")
    print("about 200–240 tok/s aggregate (34–40 per stream; 36–38 per stream in `docs/kernels.md`).\n")

    results = gate("command status", lambda: kv(session / "results.tsv")) or {}
    runs = gate("run directories", lambda: kv(session / "runs.tsv")) or {}
    required = ["sync-batched", "sync-sliced", "sync-default", "sync-restore", "quiet-before", "quiet-after",
                "batch-plain", "batch-d5-128", "batch-d5-work", "batch-regression", "batch-probe", "batch-nll-8", "batch-nll-4"]
    required += [f"{phase}-{step}" for phase, steps in CLIENT_STEPS.items() for step in steps]
    for name in required:
        if results.get(name) != "0":
            failed.append((name, f"exit status {results.get(name, 'missing')}"))

    def run_file(run, rank, file):
        return Path(runs[run]) / f"rank{rank}" / file

    clients = {phase: gate(f"{phase} client records", lambda: jsonl(session / f"client-{phase}.jsonl")) or [] for phase in SWEEP}

    def evidence(phase, event, check):
        rows = [row for row in clients[phase] if row["event"] == event]
        need(rows and check(rows), f"missing or failed {event} records")
        return rows

    ans = gate("B=1 served == bench", lambda: evidence("batched", "identity", lambda rs: all(r["pass"] for r in rs)))
    print(f"B=1 served == bench (identity and regression prompts, streamed and full): {'PASS' if ans else 'FAIL'}.")
    gate("B=1 sampled reproducibility", lambda: evidence("batched", "sampled-twice", lambda rs: all(r["same"] for r in rs)))
    sliced = gate("sliced served == bench", lambda: evidence("sliced", "concurrent-identity", lambda rs: all(r["pass"] and r["exact"] and r["streams"] == 4 for r in rs)))
    print(f"Sliced S=4 served == bench: {'PASS' if sliced else 'FAIL'}.")
    relaxed = gate("batched answer integrity", lambda: evidence("batched", "concurrent-identity", lambda rs: all(r["pass"] and not r["exact"] and r["streams"] == 8 and isinstance(r["divergence"], dict) for r in rs)))
    if relaxed:
        divs = [r["divergence"] for r in relaxed]
        first = [d["first_divergence"] for d in divs if d["first_divergence"] is not None]
        token = sum(d["first_token_divergence"] is not None for d in divs)
        lp = [d["mean_abs_delta_logprob"] for d in divs if d["mean_abs_delta_logprob"] is not None]
        print(f"Batched S=8 vs bench/alone: {len(first)}/{len(divs)} diverged including logprob bits, {token} at the token level.")
        if first:
            print(f"First differing index: min {min(first)}, median {median(first):g} (zero-based).")
        if lp:
            print(f"Mean |Δlogprob| over the matching token prefix, per-answer median/max: {median(lp):.6g}/{max(lp):.6g}.")

    print("\n| Policy | Set | Streams | Requests | TTFT p50 / max (ms) | tok/s/stream p50 | Aggregate tok/s |")
    print("|---|---|---:|---:|---:|---:|---:|")
    rates = {}
    for phase, points in SWEEP.items():
        for kind, n in points:
            def timing():
                r = speed_summary(clients[phase], kind, n)
                count = r["requests"]
                ttft = r["ttft_ms_median"], r["ttft_ms_max"]
                rate, agg = r["speed"]["tok_s_p50"], r["aggregate_tok_s"]
                rates[phase, kind, n] = (rate, agg)
                return f"{count} | {ttft[0]:.0f} / {ttft[1]:.0f} | {rate:.1f} | {agg:.1f}"
            row = gate(f"{phase} {kind} S={n} timing", timing) or "— | — | — | —"
            print(f"| {phase} | {kind} | {n} | {row} |")

    print("\n| Streams | Code batch / sliced | GSM8K batch / sliced | Thinking batch / sliced | Geometric mean ratio |")
    print("|---:|---:|---:|---:|---:|")
    candidates = []
    complete = True
    for n in (2, 3, 4):
        try:
            pairs = [(rates["batched", kind, n][0], rates["sliced", kind, n][0]) for kind in SETS]
            gm = geometric_mean(a / b for a, b in pairs)
            print(f"| {n} | " + " | ".join(f"{a:.1f} / {b:.1f}" for a, b in pairs) + f" | {gm:.3f} |")
            if gm >= 1:
                candidates.append(n)
        except KeyError:
            complete = False
    choice = str(min(candidates)) if candidates else "none at S=2–4"
    print(f"\nFirst measured crossover (geometric mean batched/sliced ≥ 1): {choice if complete else 'incomplete sweep'}.")

    def probe():
        a = probe_rows(run_file, "batch-probe", BATCHES)
        print("\n| Probe B | Step p50 / p90 (ms) | tok/s/stream | Aggregate tok/s |")
        print("|---:|---:|---:|---:|")
        for r in a:
            print(f"| {r['batch']} | {r['wall_p50_ms']:.2f} / {r['wall_p90_ms']:.2f} | {r['per_stream_tok_s']:.1f} | {r['aggregate_tok_s']:.1f} |")
        return next(r["per_stream_tok_s"] for r in a if r["batch"] == 6)

    probe_b6 = gate("probe", probe)
    print("\nS=6 HTTP vs decode-only B=6 probe (different prompts/mix; HTTP includes scheduling and prefill):")
    for kind in SETS:
        if (rate := rates.get(("batched", kind, 6))) is not None:
            one, total = rate
            eff = f"{one / probe_b6:.0%} of probe per-stream" if probe_b6 else "probe missing"
            print(f"- batched/{kind}: {eff}; {total:.1f} aggregate ({total / 480:.0%} of target, {total / 240:.0%}–{total / 200:.0%} of estimated roofline).")

    print(f"\nRegression gate on both ranks: {'PASS' if gate('regression', lambda: regression_gate(run_file, 'batch-regression')) else 'FAIL'}.")
    print("\n| NLL batch | Set | Scored tokens | ΔNLL (nats/token) | 95% paired CI | Gate |")
    print("|---:|---|---:|---:|---:|---|")

    for batch in (8, 4):
        summary = gate(f"NLL B={batch}", lambda: nll_gate(run_file, f"batch-nll-{batch}", batch, failed))
        if summary:
            gate(f"NLL B={batch} logits", lambda: logits_gate(run_file, f"batch-nll-{batch}", batch, summary))

    cancel_cases = {"disconnect-during-prefill", "disconnect-during-decode", "stop-string", "survivor-fixed128", "survivor-stage0-reasoning", "after"}
    cancel = gate("cancel under load", lambda: evidence("batched", "cancel-under-load", lambda rs: len(rs) == len(cancel_cases) and {r["case"] for r in rs} == cancel_cases and all(r["pass"] for r in rs)))
    print(f"\nCancel under load (two disconnects, stop string, two valid survivor responses, and an exact lone follow-up): {'PASS' if cancel else 'FAIL'}.")
    if cancel:
        for r in cancel:
            if (d := r.get("divergence")) is not None:
                print(f"- {r['case']}: {r['tokens']} tokens, finish `{r['finish']}`, first divergence {d['first_divergence']}, mean |Δlogprob| {d['mean_abs_delta_logprob']}.")
    drain = gate("preempt under load", lambda: evidence("default", "preempt", lambda rs: len(rs) == 1 and all(r["refused"] and r["cut"] > 0 and r["clean_exit"] for r in rs)))
    calls = gate("preempt outcomes", lambda: evidence("default", "preempt-under-load", lambda rs: len(rs) == 4 and all(r["pass"] and r["after_signal_ms"] <= 8000 for r in rs)))
    print(f"\nPreemption under load (3 s grace, refusal, shutdown error by grace + 5 s, both ranks exit 0): {'PASS' if drain and calls else 'FAIL'}.")
    if drain:
        print(f"{drain[0]['cut']} streams cut; launch exited {drain[0]['exit_s']:.2f} s after the signal.")

    print("\n## Rank agreement\n")
    for phase in SWEEP:
        def rank_check():
            r0, r1 = [run_file(f"serve-{phase}", rank, "log") for rank in (0, 1)]
            a = rank_agreement(r0, r1)
            by_mode = Counter(row[2] for row in a.values())
            widths = Counter(max(row[4:5] + row[7:]) for row in a.values())  # plain rows or DSpark streams
            if phase == "batched":
                need(all(row[2] == "plain" for row in a.values()), "a sequence of the batched plain launch did not decode plain")
                need(any(row[3] > 0 and row[4] > 1 for row in a.values()), "no batched plain steps observed")
            elif phase == "sliced":
                need(all(not row[3] for row in a.values()), "sliced launch unexpectedly batched")
            else:
                need(any(len(row) == 8 and row[6] > 0 and row[7] > 1 for row in a.values()), "no batched DSpark cycles observed")
                need(all("prefix cache flushed" in r.read_text() for r in (r0, r1)), "prefix cache flush not logged on both ranks")
            print(f"- {phase}: {len(a)} equal (tokens + digest and mode/width), zero error/desync lines. Modes: {dict(by_mode)}. Max-B histogram: {dict(sorted(widths.items()))}.")
        gate(f"{phase} rank agreement", rank_check)

    print("\n## Memory and gates\n")
    for host in ("a", "b"):
        gate(f"host-{host} memory", lambda: memory_min(session, host))

    if failed:
        print("\n**FAIL**\n")
        for name, reason in failed:
            print(f"- {name}: {reason}")
    else:
        print("\n**PASS**: correctness and operational gates. Performance comparisons are diagnostic, not gates.")
    return bool(failed)


def self_test():
    def put(path, values):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(v, separators=(",", ":")) + "\n" for v in values))

    with tempfile.TemporaryDirectory() as d:
        s = Path(d)
        cfg = s / "leo.toml"
        cfg.write_text("[serve]\nmax_sequences = 8\n# dspark_batch_from = 3\ndspark_batch_from = 6\n"
                       "\"prefill_batch_from\" = 2\n'prefill_batch_rows' = 1024\n[ports]\nhttp = 18090\n")
        serve_keys(cfg, "2")
        assert "[serve]\ndspark_batch_from = 2\n" in cfg.read_text() and "dspark_batch_from = 6" not in cfg.read_text()
        assert "\nprefill_batch_from = 9\n" in cfg.read_text() and "prefill_batch_rows" not in cfg.read_text()
        serve_keys(cfg, "2", "2", "4096")
        assert "\nprefill_batch_from = 2\nprefill_batch_rows = 4096\n" in cfg.read_text()
        serve_keys(cfg, "default", "default")
        assert cfg.read_text() == "[serve]\nmax_sequences = 8\n# dspark_batch_from = 3\n[ports]\nhttp = 18090\n"
        launches = ["batch-regression", "batch-probe", "batch-nll-8", "batch-nll-4", *[f"serve-{phase}" for phase in SWEEP]]
        steps = ["sync-batched", "sync-sliced", "sync-default", "sync-restore", "quiet-before", "quiet-after", "batch-plain", "batch-d5-128", "batch-d5-work", *launches]
        steps += [f"{phase}-{step}" for phase, tests in CLIENT_STEPS.items() for step in tests]
        (s / "results.tsv").write_text("".join(f"{step}\t0\n" for step in steps))
        (s / "runs.tsv").write_text("".join(f"{name}\t{s / name}\n" for name in launches))
        for host in ("a", "b"):
            put(s / f"mem-{host}.jsonl", [{"avail_gb": 25, "t_ms": int(time.time() * 1000)}])
        assert recent_memory(s) == 25
        for rank in (0, 1):
            r = f"rank{rank}"
            put(s / "batch-regression" / r / "regression.json", [{"rank": rank, "record": False, "pass": True, "cross_rank": {"all_equal": True}}])
            put(s / "batch-probe" / r / "probe-batch.jsonl", [{"batch": b, "step_digests": ["digest"], "per_stream_tok_s": 35., "aggregate_tok_s": 35. * b,
                  "wall_p50_ms": 28., "wall_p90_ms": 30.} for b in BATCHES])
            for b in (8, 4):
                sets = {name: {"dnll": .012 if name == "primer" else .003, "dnll_ci95_tokens": [-.002, .006], "tokens": 2 * n, "prompts": n} for name, n in NLL_PROMPTS.items()}
                put(s / f"batch-nll-{b}" / r / "log", [{"event": "nll-summary", "rank": rank, "batch": b, "sets": sets, "same_on_ranks": True}])
                put(s / f"batch-nll-{b}" / r / "nll.jsonl", [
                    {"set": name, "id": i, "rank": rank, "tokens": 2, "logits_rel_l2": [0.01, MAX_NLL_LOGITS_REL_L2]}
                    for name, n in NLL_PROMPTS.items() if name != "_all" for i in range(n)
                ])
            for phase in SWEEP:
                p = s / f"serve-{phase}" / r / "log"
                p.parent.mkdir(parents=True, exist_ok=True)
                fields = {"batched": "mode=\"plain\" batched_steps=10 max_b=4 cycles=0 batched_cycles=0 max_spec_b=0",
                          "sliced": "mode=\"dspark\" batched_steps=0 max_b=0 cycles=4 batched_cycles=0 max_spec_b=0",
                          "default": "mode=\"dspark\" batched_steps=0 max_b=0 cycles=4 batched_cycles=3 max_spec_b=4"}[phase]
                p.write_text(f"\x1b[32mINFO\x1b[0m leo_engine::engine: sequence ended id=0 tokens=10 digest=42 {fields}\nINFO leo_rank::stop: prefix cache flushed\n")

        scenarios = {
            "batched": [{"event": "identity", "pass": True}, {"event": "sampled-twice", "same": True},
                        {"event": "concurrent-identity", "pass": True, "exact": False, "streams": 8,
                         "divergence": {"first_divergence": 1, "first_token_divergence": None, "mean_abs_delta_logprob": .0001}}]
                        + [{"event": "cancel-under-load", "pass": True, "case": case} for case in
                           ("disconnect-during-prefill", "disconnect-during-decode", "stop-string", "survivor-fixed128", "survivor-stage0-reasoning", "after")],
            "sliced": [{"event": "concurrent-identity", "pass": True, "exact": True, "streams": 4}],
            "default": [{"event": "preempt", "refused": True, "cut": 1, "clean_exit": True, "exit_s": 3.2}]
                       + [{"event": "preempt-under-load", "pass": True, "after_signal_ms": 3200}] * 4,
        }
        for phase, points in SWEEP.items():
            scenarios[phase].extend({"event": "concurrent-speed-summary", "set": kind, "streams": n, "requests": max(6, 2 * n), "failed": 0,
                                     "ttft_ms_median": 25., "ttft_ms_max": 50., "speed": {"tok_s_p50": 40. if phase == "batched" and n >= 3 else 41. if phase == "sliced" else 38.},
                                     "aggregate_tok_s": 35. * n} for kind, n in points)
            # S=3 and S=4 beat sliced; S=2 does not.
            for rec in scenarios[phase]:
                if rec.get("streams") in (3, 4) and phase == "batched" and rec["event"] == "concurrent-speed-summary":
                    rec["speed"]["tok_s_p50"] = 43.
            put(s / f"client-{phase}.jsonl", scenarios[phase])

        out = io.StringIO()
        with redirect_stdout(out):
            assert not report(s)
        assert "**PASS**" in out.getvalue() and "batched/sliced ≥ 1): 3" in out.getvalue()
        # Each batched phase must show its own kind of batch, whatever the ranks agree on.
        for phase, old, new, reason in (("batched", "batched_steps=10 max_b=4", "batched_steps=0 max_b=0", "no batched plain steps observed"),
                                        ("batched", 'mode="plain"', 'mode="dspark"', "did not decode plain"),
                                        ("sliced", "batched_steps=0 max_b=0", "batched_steps=10 max_b=4", "sliced launch unexpectedly batched"),
                                        ("default", "batched_cycles=3 max_spec_b=4", "batched_cycles=0 max_spec_b=0", "no batched DSpark cycles observed")):
            logs = [s / f"serve-{phase}" / f"rank{rank}" / "log" for rank in (0, 1)]
            originals = [log.read_text() for log in logs]
            for log, original in zip(logs, originals):
                assert old in original
                log.write_text(original.replace(old, new))
            out = io.StringIO()
            with redirect_stdout(out):
                assert report(s), f"accepted: {reason}"
            assert reason in out.getvalue(), out.getvalue()
            for log, original in zip(logs, originals):
                log.write_text(original)
        # Regressions in the logits gate: a missing trace, a non-finite value on either rank,
        # and an otherwise valid value above the measured envelope must each fail independently.
        trace = s / "batch-nll-8" / "rank1" / "nll.jsonl"
        original = trace.read_text()
        for bad, reason in ((None, "missing logits rows"), (float("inf"), "invalid logits relative L2"),
                            (1.0, "above the recorded logits envelope")):
            rows = jsonl(trace)
            if bad is None:
                put(trace, [])
            else:
                rows[0]["logits_rel_l2"][0] = bad
                put(trace, rows)
            out = io.StringIO()
            with redirect_stdout(out):
                assert report(s), f"logits gate accepted {bad}"
            assert reason in out.getvalue(), out.getvalue()
            trace.write_text(original)
        p = s / "serve-batched" / "rank1" / "log"
        p.write_text(p.read_text().replace("digest=42", "digest=43"))
        put(s / "mem-b.jsonl", [{"avail_gb": 23, "t_ms": int(time.time() * 1000)}])
        out = io.StringIO()
        with redirect_stdout(out):
            assert report(s)
        assert "unequal/missing sequence" in out.getvalue() and "below the 24 GB floor" in out.getvalue()
        try:
            recent_memory(s)
        except ValueError:
            pass
        else:
            raise AssertionError("live memory guard accepted below-floor headroom")
    compare_self_test(put)
    dspark_self_test(put)
    arrival_self_test(put)
    prefill_self_test(put)
    print("batching report self-test passed (complete sweep, batch evidence, logits gate, rank mismatch, memory floor,"
          " A/B comparison, DSpark and prefill gates, quiet config and arrival modes)")


def prefill_self_test(put):
    # Pairing cancels even under resampling; unequal continuation lengths are weighted per direction.
    assert prefill_bootstrap([((.125, 1), (-.125, 1)), ((-.25, 4), (.25, 4))]) == (0., (0., 0.))
    assert prefill_bootstrap([((.125, 1), (-.125, 4)), ((.125, 3), (0., 4))])[0] == .0234375
    with tempfile.TemporaryDirectory() as d:
        s = Path(d)
        nll_runs = list(PREFILL_NLL_RUNS)
        serves = [f"serve-{arm}" for arm in (*PREFILL_PASSES, "B-warmup", "on-1-trace")]
        runs = ["A-bench", "B-bench", "B-regression", "B-prefill-probe", *nll_runs, *serves]
        (s / "runs.tsv").write_text("".join(f"{run}\t{s / run}\n" for run in runs))
        steps = ["sync-batched", "sync-B", "sync-restore", "B-warm-concurrent_speed", "prefill-gates",
                 "on-1-served_equals_bench", "on-1-trace-concurrent_speed", *runs]
        steps += [f"sync-{arm}" for arm in PREFILL_PASSES if arm != "A"]
        steps += [f"{arm}-{part}-concurrent_speed" for arm in PREFILL_PASSES for part in ("warm", "closed", "burst")]
        (s / "results.tsv").write_text("".join(f"{step}\t0\n" for step in steps))
        for run in runs:
            put(s / f"{run}.jsonl", [{"schema": 1, "event": "started", "throttle": "none"}])
        for stage in ("before", "B", "after"):
            put(s / f"quiet-{stage}.out", [{"schema": 1, "event": "quiet_status", "throttle": "none"}])
        for host in ("a", "b"):
            put(s / f"mem-{host}.jsonl", [{"avail_gb": 50, "t_ms": int(time.time() * 1000)}])
        assert recent_memory(s) == 50
        put(s / "client-on-1.jsonl", [{"event": "identity", "config": "leo@d5", "pass": True}])
        put(s / "serve-on-1-trace/rank0/serve-timeline.jsonl", [{"name": "serve_prefill_batch"}])
        for arm in PREFILL_PASSES:
            rate = {"A": 37., "off-1": 38., "on-1": 40., "off-2": 39., "on-2": 43.}[arm]
            for a in ("closed", "burst"):
                put(s / f"client-{arm}-{a}.jsonl", [
                    {"event": "concurrent-speed-summary", "set": kind, "streams": b, "arrivals": a,
                     "requests": max(6, 2 * b), "failed": 0, "ttft_ms_median": 100., "ttft_ms_p50": 100.,
                     "ttft_ms_p90": 125., "ttft_ms_max": 130., "speed": {"tok_s_p50": rate, "tok_s_pooled": rate},
                     "aggregate_tok_s": rate * b} for kind in SETS for b in ARRIVAL_BATCHES])
        for rank in (0, 1):
            r = f"rank{rank}"
            put(s / "B-regression" / r / "regression.json", [{"rank": rank, "record": False, "pass": True, "cross_rank": {"all_equal": True}}])
            for run in ("A-bench", "B-bench"):
                for f in ("identity", "regression-prompts"):
                    put(s / run / r / f"{f}-leo@d5.json", [{"prompts": [{"prompt": "x", "tokens": [1],
                                                                       "logprob_hex": ["ab"], "logprob_raw_hex": ["cd"]}]}])
            for serve in serves:
                log = s / serve / r / "log"
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_text('sequence ended id=0 tokens=10 digest=42 mode="dspark" batched_steps=0 max_b=1\n')
            for j, (name, (mix, batch, changes, sets)) in enumerate(PREFILL_NLL_RUNS.items()):
                forced = 50 * len(changes)
                controls = 4 if not changes else 0
                row = {"prompts": forced + controls, "forced": forced, "controls_equal": [controls] * 2,
                       "controls_taps_equal": [controls] * 2, "buckets": {
                           path: {"forced": 50, "distinct": 50, "logits_rel_l2_max": .001,
                                  "top1_equal": [50, 50], "taps_rel_l2_max": .0001, "gate": False,
                                  "dnll_symmetric": .001, "dnll_ci95_texts": [-.006, .004]} for path in changes}}
                summaries = ({"_all": row, **{k: {"buckets": {}} for k in sets}}
                             if len(sets) > 1 else {sets[0]: row})
                put(s / name / r / "log", [{"event": "nll-prefill-batch-summary", "rank": rank, "batch": batch,
                    "cuts": list(mix), "gate_nats": .005, "same_on_ranks": True, "sets": summaries}])
                scores = {"tokens": [0], "plain_hex": ["000080bf"], "rows_hex": ["000080bf"]}
                records = [{"rank": rank, "set": sets[i % len(sets)], "control": False, "part_sha": f"{j * 1000 + k * 50 + i:064x}",
                            "own_path": path.split("->")[0], "path": path.split("->")[1], "from_old": scores, "from_new": scores}
                           for k, path in enumerate(changes) for i in range(50)]
                records += [{"rank": rank, "set": sets[0], "control": True}] * controls
                put(s / name / r / "nll.jsonl", records)

        def check(status, message, gates_only=False):
            out = io.StringIO()
            with redirect_stdout(out):
                assert prefill_report(s, gates_only) == status
            assert message in out.getvalue(), out.getvalue()

        check(0, "+3.0 [+2.0, +4.0]; spread 1.0/3.0")
        code = s / nll_runs[0] / "rank0/nll.jsonl"
        original_scores = code.read_text()
        for altered, diagnostic in ((original_scores.replace('"rows_hex":["000080bf"]', '"rows_hex":["000000c0"]'),
                                     "pooled bucket ΔNLL gate failed"),
                                    (original_scores.replace(f'"part_sha":"{0:064x}"', f'"part_sha":"{4000:064x}"'),
                                     "need ≥ 100 distinct texts, got 99")):
            code.write_text(altered)
            check(0, diagnostic, gates_only=True)
            check(1, diagnostic)
        code.write_text(original_scores)
        logs = [s / "prefill-nll-0" / f"rank{rank}" / "log" for rank in (0, 1)]
        original = [p.read_text() for p in logs]
        for p, content in zip(logs, original):
            p.write_text(content.replace('"controls_taps_equal":[4,4]', '"controls_taps_equal":[3,4]'))
        check(1, "a same-path control differs", gates_only=True)
        for p, content in zip(logs, original):
            p.write_text(content)
        logs[1].write_text(original[1].replace('"same_on_ranks":true', '"same_on_ranks":false'))
        check(1, "incorrect mix or ranks disagree", gates_only=True)


def arrival_self_test(put):
    def sample(kind, batch, arrivals):
        return {"event": "concurrent-speed-summary", "set": kind, "streams": batch, "arrivals": arrivals,
                "requests": max(6, 2 * batch), "failed": 0, "ttft_ms_median": 65., "ttft_ms_p50": 65.,
                "ttft_ms_p90": 109., "ttft_ms_max": 120., "speed": {"tok_s_p50": 40., "tok_s_pooled": 41.},
                "aggregate_tok_s": 140.}

    with tempfile.TemporaryDirectory() as d:
        s = Path(d)
        cfg, overlay = s / "leo.toml", s / "overlay.toml"
        cfg.write_text('[serve]\nmax_sequences = 8\n"feature" = false\n[ports]\nhttp = 18090\n')
        overlay.write_text('feature = true\n# A comment\nother_feature = 4\n')
        serve_overlay(cfg, overlay)
        assert cfg.read_text() == '[serve]\nfeature = true\nother_feature = 4\nmax_sequences = 8\n[ports]\nhttp = 18090\n'
        overlay.write_text('max_sequences = 2\n')
        try:
            serve_overlay(cfg, overlay)
        except ValueError:
            pass
        else:
            raise AssertionError("overlay changed sweep controls")

        for phase in ("A1", "spec", "batched-prefill"):
            for arrivals in ("closed", "burst"):
                source = "spec" if (phase, arrivals) == ("spec", "closed") else f"{phase}-{arrivals}"
                put(s / f"client-{source}.jsonl", [sample(kind, batch, arrivals) for kind in SETS for batch in ARRIVAL_BATCHES])
        archive = sample("code", 6, "closed")
        for k in ("arrivals", "ttft_ms_p50", "ttft_ms_p90"):
            del archive[k]
        reference = s / "archive.jsonl"
        put(reference, [archive] + [{"event": "concurrent-speed", "set": "code", "streams": 6,
                                     "index": i, "ttft_ms": 10. * (i + 1)} for i in range(12)])

        def check():
            failed, out = [], io.StringIO()
            with redirect_stdout(out):
                arrival_table(s, lambda name, fn: guarded(failed, name, fn), True, True, reference)
            assert "| code | 6 | closed | archived | 40.0 | 41.0 | 65.0 | 109.0 | 140.0 | +19.5 |" in out.getvalue()
            return failed

        assert not check()
        wrong = s / "client-batched-prefill-burst.jsonl"
        wrong.write_text(wrong.read_text().replace('"burst"', '"closed"'))
        assert ("batched-prefill/code B=6/burst", "missing or duplicate summary") in check()


def dspark_self_test(put):
    with tempfile.TemporaryDirectory() as d:
        s = Path(d)
        runs = ["A1-bench", "A2-bench", "B-bench", "B-work", "B-regression", "B-nll-8", "B-nll-4", "B-nll-ragged", "B-nll-uniform", "B-probe-batch", "B-probe-verify", "B-probe-draft", "B-probe-stages", "B-probe-moe"]
        phases = ("A1", "spec", "plain", "sliced", "repeat", "trace", "shipped", "A2")
        runs += ["serve-" + p for p in phases]
        (s / "runs.tsv").write_text("".join(f"{name}\t{s / name}\n" for name in runs))
        for name in runs:
            put(s / f"{name}.jsonl", [{"schema": 1, "event": "started", "throttle": "none"}])
        steps = ["sync-batched", "sync-B", "sync-A2", "sync-restore", "quiet-before", "quiet-B", "quiet-A2", "quiet-after"]
        steps += [x for x in runs if not x.startswith("serve-")]
        steps += ["A1-concurrent_speed", "A2-concurrent_speed", "spec-served_equals_bench", "spec-sampled_request", "spec-concurrent_equals_bench", "spec-cancel_under_load", "sliced-concurrent_equals_bench", "spec-staggered_join", "shipped-staggered_join", "shipped-preempt_under_load", "shipped-concurrent_speed"]
        steps += ["sync-" + p for p in ("spec", "plain", "sliced", "repeat", "trace", "shipped")]
        steps += [p + "-concurrent_speed" for p in DSPARK_SPEED]
        (s / "results.tsv").write_text("".join(f"{x}\t0\n" for x in steps))
        (s / "bins.tsv").write_text("A\tleoctl\tabc\n")
        (s / "builds.txt").write_text("test build\n")
        for host in ("a", "b"):
            put(s / f"mem-{host}.jsonl", [{"avail_gb": 25}])
        for q in ("quiet-before", "quiet-B", "quiet-A2", "quiet-after"):
            put(s / (q + ".out"), [{"schema": 1, "event": "quiet_status", "throttle": "none", "hours": None, "watts": None}])
        for rank in (0, 1):
            for arm in ("A1-bench", "B-bench", "A2-bench"):
                root = s / arm / f"rank{rank}"
                root.mkdir(parents=True, exist_ok=True)
                for file in ("identity-leo@d5.json", "regression-prompts-leo@d5.json"):
                    (root / file).write_text(json.dumps({"prompts": [{"prompt": "p", "tokens": [1], "logprob_hex": ["ab"], "logprob_raw_hex": ["ab"]}]}))
            put(s / "B-regression" / f"rank{rank}" / "regression.json", [{"rank": rank, "record": False, "pass": True, "cross_rank": {"all_equal": True}}])
            for name, batch, rows in (("B-nll-8", 8, None), ("B-nll-4", 4, None), ("B-nll-ragged", 6, [6, 5, 5, 4, 3, 2]), ("B-nll-uniform", 6, [5])):
                summary = {"event": "nll-summary", "rank": rank, "same_on_ranks": True, "batch": batch,
                           "sets": {k: {"prompts": n, "tokens": 10, "dnll": .012 if k == "primer" and rows is None else .001} for k, n in NLL_PROMPTS.items()}}
                if rows is not None:
                    summary["verify_rows"] = rows
                put(s / name / f"rank{rank}" / "log", [summary])
            for name in runs:
                if not name.startswith("serve-"):
                    path = s / name / f"rank{rank}" / "log"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not path.exists():
                        path.write_text("INFO completed\n")
        for phase in phases:
            rows, logs = [], ["INFO admission max_sequences=8"]
            next_id = 1
            for kind in (("code",) if phase == "trace" else SETS):
                for batch in ((1,) if phase in ("A1", "A2") and kind == "code" else DSPARK_SPEED.get(phase, ())):
                    count = max(6, 2 * batch)
                    rows.append({"event": "concurrent-speed-summary", "set": kind, "streams": batch, "requests": count,
                                 "failed": 0, "ttft_ms_median": 10, "ttft_ms_max": 20, "speed": {"tok_s_p50": 30}, "aggregate_tok_s": 100})
                    for _ in range(count):
                        rid = str(next_id)
                        next_id += 1
                        rows.append({"event": "concurrent-speed", "set": kind, "streams": batch, "response_id": "chatcmpl-" + rid})
                        mode = "plain" if phase == "plain" else "dspark"
                        logs.append(f"INFO sequence ended id={rid} tokens=4 digest=abc mode={mode} batched_steps=0 max_b=0 cycles=1 batched_cycles=1 max_spec_b=2")
                        if mode == "dspark":
                            logs.append(json.dumps({"event": "dspark_request", "id": int(rid), "tokens": 5 if rid == "1" else 3, "cycles": 1, "trace": [[5, 6, 2, 10, 12, 2, 3, 10]]}))
            if phase in ("spec", "shipped"):
                for i in range(4):
                    rid = str(next_id); next_id += 1
                    logs.append(f"INFO sequence ended id={rid} tokens=4 digest=abc mode=dspark batched_steps=0 max_b=0 cycles=1 batched_cycles=1 max_spec_b=2")
                    logs.append(json.dumps({"event": "dspark_request", "id": int(rid), "tokens": 3, "cycles": 1, "trace": [[5, 6, 2, 10, 12, 2, 3, 10]]}))
                    rows.append({"event": "staggered-join", "stream": i, "request_id": int(rid), "early": i < 2, "prefix_before_join": 12 if i < 2 else 0, "first_ms": 1 if i < 2 else 3, "sent_ms": 0 if i < 2 else 2, "ended_ms": 4})
            if next_id == 1:
                logs.append("INFO sequence ended id=1 tokens=4 digest=abc mode=dspark batched_steps=0 max_b=0 cycles=1 batched_cycles=1 max_spec_b=2")
            if phase == "spec":
                rows.extend([{"event": "identity", "pass": True}, {"event": "cancel-under-load", "pass": True}, {"event": "concurrent-identity", "pass": True}, {"event": "sampled-twice", "same": True}])
            if phase == "sliced":
                rows.append({"event": "concurrent-identity", "pass": True, "exact": True, "streams": 4})
            if phase == "shipped":
                rows.append({"event": "preempt-under-load", "pass": True})
            put(s / f"client-{phase}.jsonl", rows)
            for rank in (0, 1):
                p = s / ("serve-" + phase) / f"rank{rank}" / "log"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("\n".join(logs) + "\n")
        timeline = []
        for batch in (2, 6):
            timeline.append({"id": batch, "name": "serve_spec_batch", "bytes": batch, "start_ns": 0, "end_ns": 10000000})
            for phase in ("begin", "verify", "prepare", "read", "settle", "draft", "finish"):
                timeline.append({"id": batch, "name": "serve_spec_model_" + phase, "aux": 100})
        put(s / "serve-trace/rank0/serve-timeline.jsonl", timeline)
        verify, draft = [], []
        for batch in (2, 6):
            for comm in ("tp", "identity"):
                verify.append({"streams": batch, "rows": [5] * batch, "part": "all", "accepted": "all", "collective": comm, "wall_p50_ms": 5})
                draft.append({"streams": batch, "path": "after-read", "mode": "batched", "collective": comm, "wall_p50_ms": 2})
        put(s / "B-probe-verify/rank0/probe-verify-batch.jsonl", verify)
        put(s / "B-probe-draft/rank0/probe-draft.jsonl", draft)
        put(s / "B-probe-stages/rank0/probe-stages.jsonl", [{}])
        put(s / "B-probe-moe/rank0/probe-moe.jsonl", [{}])
        def verdict():
            out = io.StringIO()
            with redirect_stdout(out):
                bad = dspark_report(s)
            return bad, out.getvalue()
        bad, out = verdict()
        assert not bad, out
        mutations = [(s / "results.tsv", lambda x: x.replace("B-regression\t0", "B-regression\t1"), "B-regression"),
                     (s / "B-regression/rank0/regression.json", lambda x: x.replace('"pass":true', '"pass":false'), "rank 0: regression failed"),
                     (s / "B-regression/rank0/regression.json", lambda x: x.replace('"record":false', '"record":true'), "rank 0: regression failed"),
                     (s / "B-regression/rank1/regression.json", lambda x: x.replace('"rank":1', '"rank":0'), "rank 1: regression failed"),
                     (s / "B-regression/rank1/regression.json", lambda x: x.replace('"all_equal":true', '"all_equal":false'), "rank 1: regression failed"),
                     (s / "B-nll-8/rank0/log", lambda x: x.replace('0.001', '0.006'), "NLL"),
                     (s / "serve-spec/rank1/log", lambda x: x.replace('digest=abc', 'digest=def', 1), "rank digests"),
                     (s / "mem-a.jsonl", lambda x: x.replace('25', '23'), "memory"),
                     (s / "quiet-after.out", lambda x: x.replace('"none"', '"hard"'), "quiet"),
                     (s / "client-spec.jsonl", lambda x: x.replace('"pass":true', '"pass":false', 1), "identity"),
                     (s / "serve-trace/rank0/serve-timeline.jsonl", lambda x: x.replace('serve_spec_model_begin', 'missing_begin'), "cycle split")]
        mutations += [(s / f"{name}/rank0/log", lambda x: x.replace('0.001', '0.006'), name) for name in ("B-nll-4", "B-nll-ragged", "B-nll-uniform")]
        mutations += [(s / "A1-bench/rank0/identity-leo@d5.json", lambda x: x.replace('"ab"', '"cd"', 1), "bench bits"),
                      (s / "mem-b.jsonl", lambda x: x.replace('25', '23'), "memory b"),
                      (s / "builds.txt", lambda x: "", "build provenance"),
                      (s / "client-sliced.jsonl", lambda x: x.replace('"exact":true', '"exact":false'), "sliced exact"),
                      (s / "client-spec.jsonl", lambda x: x.replace('"same":true', '"same":false'), "sampled determinism"),
                      (s / "client-spec.jsonl", lambda x: x.replace('staggered-join', 'missing-join'), "staggered join"),
                      (s / "client-shipped.jsonl", lambda x: x.replace('staggered-join', 'missing-join'), "shipped policy"),
                      (s / "client-spec.jsonl", lambda x: x.replace('cancel-under-load', 'missing-cancel'), "cancel-under-load"),
                      (s / "client-shipped.jsonl", lambda x: x.replace('preempt-under-load', 'missing-preempt'), "preempt-under-load"),
                      (s / "client-spec.jsonl", lambda x: x.replace('"failed":0', '"failed":1', 1), "spec code B=1"),
                      (s / "client-spec.jsonl", lambda x: x.replace('chatcmpl-', 'invalid-', 1), "cycle attribution"),
                      (s / "A2-bench/rank0/regression-prompts-leo@d5.json", lambda x: x.replace('"ab"', '"cd"', 1), "bench bits")]
        for phase in phases:
            mutations.append((s / f"serve-{phase}/rank1/log", lambda x: x.replace('digest=abc', 'digest=def', 1), f"{phase} rank digests"))
        for phase, batches in DSPARK_SPEED.items():
            for kind in (("code",) if phase == "trace" else SETS):
                for batch in batches:
                    def remove_summary(text, kind=kind, batch=batch):
                        return "\n".join(line for line in text.splitlines() if not ((r := json.loads(line)).get("event") == "concurrent-speed-summary" and r.get("set") == kind and r.get("streams") == batch)) + "\n"
                    mutations.append((s / f"client-{phase}.jsonl", remove_summary, f"{phase} {kind} B={batch}"))
        mutations += [(s / "B-work/rank1/log", lambda x: x + "ERROR rank: synthetic\n", "non-serving rank logs"),
                      (s / "B-regression.jsonl", lambda x: x.replace('"none"', '"hard"'), "launch throttle")]
        for path, _, _ in mutations:
            assert path.exists()
        for path, change, label in mutations:
            old = path.read_text(); changed = change(old)
            assert changed != old, (path, label)
            path.write_text(changed)
            bad, out = verdict()
            assert bad and label.lower() in out.lower(), (label, out)
            path.write_text(old)
        # Both ranks agree, but the shipped launch decoded plain.
        logs = [s / "serve-shipped" / f"rank{rank}" / "log" for rank in (0, 1)]
        originals = [log.read_text() for log in logs]
        for log, original in zip(logs, originals):
            log.write_text(original.replace("mode=dspark", "mode=plain"))
        bad, out = verdict()
        assert bad and "a shipped staggered request did not decode with DSpark" in out, out
        for log, original in zip(logs, originals):
            log.write_text(original)


def compare_self_test(put):
    with tempfile.TemporaryDirectory() as d:
        s = Path(d)
        cfg = s / "leo.toml"
        cfg.write_text("[serve]\nmax_sequences = 8\n# [quiet]\n# hours = \"22:00-07:00\"\n")
        assert quiet_config(cfg) == {"hours": None, "watts": None}
        cfg.write_text("[quiet]\n# watts = 9\nhours = \"22:00-07:00\"  # local\nwatts = 40\n[serve]\nwatts = 1\n")
        assert quiet_config(cfg) == {"hours": "22:00-07:00", "watts": 40}
        cfg.write_text("[quiet]\nwatts = 4.5\n")
        try:
            quiet_config(cfg)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted an unreadable quiet setting")

        arms = ("A", "B", "A2")
        launches = [f"{arm}-{step}" for arm in ("A", "B") for step in ("bench-plain", "probe", "probe-trace", "stages")]
        launches += [f"serve-{arm}-{serve}" for arm in ("A", "B") for serve in ("plain", "trace")]
        launches += ["B-regression", "B-nll-8", "B-nll-4", "A2-probe", "serve-A2-plain"]
        steps = ["sync-batched", "quiet-before", "port-remote", "sync-B", "quiet-B", "sync-A2", "quiet-A2",
                 "sync-restore", "quiet-after", "B-regression", "B-nll-8", "B-nll-4"]
        steps += [f"sha-{w}-{n}" for w in ("local", "remote") for n in ("workloads", "batch-nll")]
        steps += [f"{arm}-{step}" for arm in ("A", "B") for step in FULL_ARM] + [f"A2-{step}" for step in REPEAT_ARM]
        (s / "results.tsv").write_text("".join(f"{step}\t0\n" for step in steps))
        (s / "runs.tsv").write_text("".join(f"{key}\t{s / key}\n" for key in launches))
        (s / "bins.tsv").write_text("".join(f"{arm}\t{n}\t{arm * 64}\n" for arm in "AB" for n in ("leoctl", "leo-rank", "leo-shmd"))
                                    + "test\thttp_e2e\t" + "c" * 64 + "\n")
        for key in launches:
            (s / f"{key}.jsonl").write_text('INFO starting\n{"run_dir":"x","throttle":"none","schema":1,"event":"started"}\n')
        status = {"hours": None, "watts": None, "tz": "UTC", "throttle": "none", "schema": 1, "event": "quiet_status",
                  "override": {"mode": "off", "watts": None, "until": 100, "set_at": 50, "live": True}}
        for name in ("before", "B", "A2", "after"):
            (s / f"quiet-{name}.out").write_text("--- quiet: hours unset\n" + json.dumps(status) + "\n")
        for host in ("a", "b"):
            put(s / f"mem-{host}.jsonl", [{"avail_gb": 30, "t_ms": 1}])
        golden = {"config": "leo", "prompts": [{"prompt": "fixed128", "tokens": [1, 2], "logprob_hex": ["a", "b"], "logprob_raw_hex": ["a", "c"]}]}
        for rank in (0, 1):
            r = f"rank{rank}"
            for arm in ("A", "B"):
                for file in ("identity-leo.json", "regression-prompts-leo.json"):
                    put(s / f"{arm}-bench-plain" / r / file, [golden])
                trace = s / f"{arm}-probe-trace" / r
                put(trace / "probe-batch.jsonl", [{"batch": n, "collective": c, "step_digests": [f"d{n}{c}{rank if c == 'identity' else ''}"],
                                                   "per_stream_tok_s": 40., "aggregate_tok_s": n * 40., "wall_p50_ms": 25.}
                                                  for n in (1, 4) for c in ("tp", "identity")])
                for file in ("native-timeline.jsonl", "probe-timeline.jsonl"):
                    put(trace / file, [{"name": "x"}])
                put(s / f"serve-{arm}-trace" / r / "serve-timeline.jsonl", [{"name": "x"}])
            for arm in arms:
                speed = 45. if arm == "B" else 40.
                put(s / f"{arm}-probe" / r / "probe-batch.jsonl", [{"batch": b, "collective": "tp", "step_digests": [f"d{b}tp"], "per_stream_tok_s": speed,
                                                                  "aggregate_tok_s": speed * b, "wall_p50_ms": 1000 / speed} for b in COMPARE_BATCHES])
                for serve in (("plain", "trace") if arm != "A2" else ("plain",)):
                    p = s / f"serve-{arm}-{serve}" / r / "log"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text("\x1b[32mINFO\x1b[0m leo_rank::serve: admission max_sequences=8 max_batch=8\n"
                                 + "".join(f'INFO sequence ended id={i} tokens=48 digest={i:x} mode="plain" batched_steps={40 if i else 0} max_b={4 if i else 0}\n'
                                           for i in range(3)))
            put(s / "B-regression" / r / "regression.json", [{"rank": rank, "record": False, "pass": True, "cross_rank": {"all_equal": True}}])
            for b in (8, 4):
                sets = {name: {"dnll": .001, "dnll_ci95_tokens": [-.002, .004], "tokens": 2 * n, "prompts": n} for name, n in NLL_PROMPTS.items()}
                put(s / f"B-nll-{b}" / r / "log", [{"event": "nll-summary", "rank": rank, "batch": b, "sets": sets, "same_on_ranks": True}])
                put(s / f"B-nll-{b}" / r / "nll.jsonl", [{"set": name, "id": i, "rank": rank, "tokens": 2, "logits_rel_l2": [0.01, 0.02]}
                                                       for name, n in NLL_PROMPTS.items() if name != "_all" for i in range(n)])
        for arm in arms:
            if arm != "A2":
                put(s / f"client-{arm}-identity.jsonl", [{"event": "identity", "config": "leo", "pass": True}] * 4)
            for kind, streams in COMPARE_SPEED.items():
                if arm == "A2" and kind == "trace":
                    continue
                rows = []
                for n in streams:
                    count = max(6, 2 * n)
                    if kind != "long":
                        rows += [{"event": "concurrent-speed", "set": "code", "streams": n, "tokens": 48}] * count
                    rows.append({"event": "concurrent-speed-summary", "set": "code", "streams": n, "requests": count, "failed": 0,
                                 "ttft_ms_median": 300., "ttft_ms_max": 900., "speed": {"tok_s_p50": 35.}, "aggregate_tok_s": 30. * n})
                put(s / f"client-{arm}-{kind}.jsonl", rows)

        def check(fails, *expected):
            out = io.StringIO()
            with redirect_stdout(out):
                assert bool(compare_report(s)) == fails, out.getvalue()
            for text in expected:
                assert text in out.getvalue(), (text, out.getvalue())

        check(False, "**PASS**", "| 4 | 25.00 / 22.22 / 25.00 |", "1.125 | equal |", "is bit-equal to A", "All 17 launches")
        # Each regression alone fails the comparison.
        regressions = [
            (s / "quiet-after.out", lambda t: t.replace('"until": 100', '"until": 200'), "quiet setup differs"),
            (s / "A-probe-trace" / "rank0" / "probe-batch.jsonl", lambda t: t.replace("d4tp", "d4xx"), "probe digests differ"),
            (s / "B-nll-8" / "rank1" / "nll.jsonl", lambda t: t.replace("0.02", "1.0", 1), "above the recorded logits envelope"),
            (s / "client-B-short.jsonl", lambda t: t.replace('"tokens":48', '"tokens":49', 1), "above the 48-token cap"),
            (s / "serve-B-trace" / "rank1" / "log", lambda t: t.replace("digest=1 ", "digest=9 "), "unequal/missing sequence"),
            (s / "serve-A2-plain" / "rank0" / "log", lambda t: t.replace("max_sequences=8", "max_sequences=4"), "did not report max_sequences=8"),
            (s / "A2-probe" / "rank1" / "probe-batch.jsonl", lambda t: t.replace('"d8tp"', '"d8xx"'), "probe digests differ"),
            (s / "client-A-identity.jsonl", lambda t: t.replace('"pass":true', '"pass":false', 1), "failed identity records"),
            (s / "B-regression.jsonl", lambda t: t.replace('"none"', '"120"'), "launched with throttle 120"),
        ]
        for path, change, reason in regressions:
            original = path.read_text()
            path.write_text(change(original))
            check(True, reason)
            path.write_text(original)
        def both(run, file, old, new):
            for rank in (0, 1):
                p = s / run / f"rank{rank}" / file
                p.write_text(p.read_text().replace(old, new))

        # Trace capture must leave the B=4 digests alone (both ranks' traced tp rows changed together).
        both("B-probe-trace", "probe-batch.jsonl", "d4tp", "d4xx")
        check(True, "trace capture changed the B=4 step digests")
        both("B-probe-trace", "probe-batch.jsonl", "d4xx", "d4tp")
        # The baseline must repeat itself bit for bit.
        both("A2-probe", "probe-batch.jsonl", '"d8tp"', '"d8xx"')
        check(True, "the A repeat's step digests differ from A's")
        both("A2-probe", "probe-batch.jsonl", '"d8xx"', '"d8tp"')
        # Candidate decode and B=1 reference differences across arms are reported, not gated; a skipped repeat is allowed.
        both("B-probe", "probe-batch.jsonl", '"d6tp"', '"d6xx"')
        both("B-bench-plain", "regression-prompts-leo.json", '"b"', '"z"')
        results = s / "results.tsv"
        results.write_text("".join(line + "\n" for line in results.read_text().splitlines() if not line.startswith(("sync-A2", "quiet-A2", "A2-"))))
        check(False, "**PASS**", "| differ |", "regression-prompts-leo.json: B's plain bench differs from A in fixed128", "did not run")

PREFILL_MIXES = {
    (8, 24): (2, ("grouped->nax", "unsorted->nax")),
    (8, 16): (2, ("grouped->unsorted",)),
    (31, 31): (2, ("unsorted->nax",)),
    (0,): (4, ()),
}
PREFILL_NLL_RUNS = {
    f"prefill-nll-{prefix}{'-'.join(map(str, mix))}": (mix, *PREFILL_MIXES[mix], sets)
    for prefix, mixes, sets in (("", PREFILL_MIXES, ("humaneval", "mbpp")),
                                ("gsm8k-", ((8, 24), (8, 16)), ("gsm8k",)))
    for mix in mixes
}
PREFILL_MIN_DISTINCT = 100
PREFILL_PASSES = ("A", "off-1", "on-1", "off-2", "on-2")
PREFILL_OPTIONAL = "on-rows-1024"


def prefill_delta(scores):
    n = len(scores["tokens"])
    need(n > 0 and len(scores["plain_hex"]) == len(scores["rows_hex"]) == n, "invalid continuation scores")

    def logprob(value):
        data = bytes.fromhex(value)
        need(len(data) == 4, "invalid f32 logprob")
        return struct.unpack("<f", data)[0]

    delta = 0.0
    for old, new in zip(scores["plain_hex"], scores["rows_hex"]):
        delta += logprob(old) - logprob(new)
    need(math.isfinite(delta), "non-finite NLL difference")
    return delta, n


def prefill_bootstrap(texts):
    """PathTotals::symmetric and path_bootstrap from leo-rank/src/nll.rs."""
    state, mask = 0x6c656f6e6c6c, (1 << 64) - 1
    n = len(texts)
    need(n > 0, "no distinct texts to resample")

    def symmetric(indices):
        old = new = n_old = n_new = 0
        for i in indices:
            (a, na), (b, nb) = texts[i]
            old += a
            n_old += na
            new += b
            n_new += nb
        return (old / n_old + new / n_new) / 2

    def draw():
        nonlocal state
        state = (state + 0x9e3779b97f4a7c15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
        return (z ^ (z >> 31)) % n

    estimates = sorted(symmetric(draw() for _ in texts) for _ in range(10_000))

    def percentile(p):
        index = (len(estimates) - 1) * p
        i = math.floor(index)
        return estimates[i] + (index - i) * (estimates[i + 1] - estimates[i])

    return symmetric(range(n)), (percentile(.025), percentile(.975))


def prefill_exactness(run_file, gate, bucket_gate):
    def refs():
        for file in ("identity-leo@d5.json", "regression-prompts-leo@d5.json"):
            records = []
            for run in ("A-bench", "B-bench"):
                for rank in (0, 1):
                    data = json.loads(run_file(run, rank, file).read_text())
                    records.append([(p["prompt"], p["tokens"], p["logprob_hex"], p["logprob_raw_hex"]) for p in data["prompts"]])
            need(records[0] and all(r == records[0] for r in records), f"{file}: baseline/candidate/rank bits differ")
        return True

    pooled = {path: {} for _, paths in PREFILL_MIXES.values() for path in paths}

    def collect(run, sets, summary):
        rows = jsonl(run_file(run, 0, "nll.jsonl"))
        need(len(rows) == summary["prompts"] and all(r["rank"] == 0 and r["set"] in sets for r in rows),
             "missing or mislabeled per-text records")
        records = [(f"{r['own_path']}->{r['path']}", r) for r in rows if not r["control"]]
        reported = {path: row["forced"] for path, row in summary["buckets"].items() if row["forced"]}
        need(Counter(path for path, _ in records) == reported, "per-text records disagree with bucket counts")
        for path, r in records:
            digest = r["part_sha"]
            need(path in pooled and isinstance(digest, str) and len(digest) == 64, "unexpected transition or invalid part SHA")
            scores = prefill_delta(r["from_old"]), prefill_delta(r["from_new"])
            pooled[path].setdefault(digest, scores)

    def nll(run, mix, batch, expected, sets):
        label = ",".join(map(str, mix))
        a, b = [nll_summary(run_file(run, rank, "log"), event="nll-prefill-batch-summary") for rank in (0, 1)]
        need((a["rank"], b["rank"]) == (0, 1) and a["sets"] == b["sets"] and all(
            x["same_on_ranks"] and x["batch"] == batch and x["cuts"] == list(mix) and x["gate_nats"] == .005
            for x in (a, b)), "incorrect mix or ranks disagree")
        pooled_key = "_all" if len(sets) > 1 else sets[0]
        need(a["sets"].keys() == set(sets) | {pooled_key}, "missing workload sets")
        p = a["sets"][pooled_key]
        equal, controls = p["controls_equal"]
        forced = p["forced"]
        need(equal == controls and p["controls_taps_equal"] == [controls, controls] and controls + forced == p["prompts"],
             "a same-path control differs")
        if not expected:
            need(controls > 0 and forced == 0, "uncut mix has no controls or changed paths")
        actual = {path for path, row in p["buckets"].items() if row["forced"]}
        bucket_gate(f"{run} coverage", lambda: need(actual == set(expected), f"wanted {expected}, got {sorted(actual)}"))
        bucket_gate(f"{run} records", lambda: collect(run, sets, p))
        for name, summary in a["sets"].items():
            for path, row in sorted(summary["buckets"].items()):
                if row["forced"]:
                    lo, hi = row["dnll_ci95_texts"]
                    print(f"| {label} | {name if name != '_all' else 'code (all)'} | {path} | {row['distinct']} | "
                          f"{row['dnll_symmetric']:+.6f} [{lo:+.6f}, {hi:+.6f}] | {row['logits_rel_l2_max']:.6g} | "
                          f"{'/'.join(map(str, row['top1_equal']))} | {row['taps_rel_l2_max']:.6g} |")
        return (f"{'+'.join(sets)} {label}", equal, controls)

    def pooled_gate(path, samples):
        n = len(samples)
        delta, (lo, hi) = prefill_bootstrap(list(samples.values()))
        enough = n >= PREFILL_MIN_DISTINCT
        within = -.005 <= lo <= hi <= .005
        print(f"| {path} | {n} | {delta:+.6f} [{lo:+.6f}, {hi:+.6f}] | {'PASS' if enough and within else 'FAIL'} |")
        need(enough, f"need ≥ {PREFILL_MIN_DISTINCT} distinct texts, got {n}")
        need(within, "pooled bucket ΔNLL gate failed")

    print(f"Regression gate (both ranks): {'PASS' if gate('regression', lambda: regression_gate(run_file, 'B-regression')) else 'FAIL'}.")
    print(f"B=1 bench references (baseline, candidate, both ranks): {'PASS' if gate('bench bits', refs) else 'FAIL'}.\n")
    print("Per-set bench summaries (informational):\n")
    print("| Part cuts | Set | MoE transition | Distinct texts | Paired ΔNLL [95% text CI] | Max logits rel L2 | First top-1 equal | Max taps rel L2 |")
    print("|---|---|---|---:|---|---:|---:|---:|")
    controls = []
    for run, args in PREFILL_NLL_RUNS.items():
        checked = gate(run, lambda run=run, args=args: nll(run, *args))
        if checked:
            controls.append(checked)
    print("\nByte-equal same-path controls, including taps: " + "; ".join(f"{mix}: {eq}/{n}" for mix, eq, n in controls) + ".")
    print("\nPooled gate: one observation per part token sequence and transition.\n")
    print("| MoE transition | Distinct texts | Paired ΔNLL [95% text CI] | Gate |")
    print("|---|---:|---|---|")
    for path, samples in sorted(pooled.items()):
        bucket_gate(path, lambda path=path, samples=samples: pooled_gate(path, samples))


def prefill_report(session, gates_only=False):
    failed, bucket_failed = [], []
    def gate(name, fn):
        return guarded(failed, name, fn)

    print("# Batched prefill\n")
    runs = gate("runs", lambda: kv(session / "runs.tsv")) or {}
    def run_file(run, rank, file):
        return Path(runs[run]) / f"rank{rank}" / file

    prefill_exactness(run_file, gate, lambda name, fn: guarded(bucket_failed, name, fn))
    bucket_result = "FAIL" if bucket_failed else "PASS"
    print(f"\nBucket ΔNLL and coverage: **{bucket_result}** (does not stop the sweep).")
    for name, detail in bucket_failed:
        print(f"- {name}: {detail}")
    if not gates_only:
        results = gate("steps", lambda: kv(session / "results.tsv")) or {}
        arms = PREFILL_PASSES + ((PREFILL_OPTIONAL,) if f"sync-{PREFILL_OPTIONAL}" in results else ())
        required = ["sync-batched", "sync-B", "sync-restore", "A-bench", "B-bench", "B-regression", "prefill-gates",
                    "B-prefill-probe", "B-warm-concurrent_speed", "on-1-served_equals_bench", "on-1-trace-concurrent_speed"]
        required += list(PREFILL_NLL_RUNS)
        required += [f"sync-{arm}" for arm in arms if arm != "A"]
        required += [f"{arm}-{part}-concurrent_speed" for arm in arms for part in ("warm", "closed", "burst")]
        for step in required:
            if results.get(step) != "0":
                failed.append((step, f"exit status {results.get(step, 'missing')}"))

        def quiet():
            setup = [last_event(session / f"quiet-{stage}.out", "quiet_status") for stage in ("before", "B", "after")]
            need(all(r["throttle"] == "none" and quiet_setup(r) == quiet_setup(setup[0]) for r in setup),
                 "quiet setup changed or throttle active")
            for run in runs:
                need(last_event(session / f"{run}.jsonl", "started")["throttle"] == "none", f"{run}: throttled launch")
            return True

        def identity():
            rows = [r for r in jsonl(session / "client-on-1.jsonl") if r["event"] == "identity"]
            need(rows and all(r["pass"] is True and r["config"] == "leo@d5" for r in rows), "missing or failed identity records")
            return True

        def trace():
            rows = jsonl(run_file("serve-on-1-trace", 0, "serve-timeline.jsonl"))
            need(rows, "empty trace cell timeline")
            print(f"- Trace cell: {sum(r['name'] == 'serve_prefill_batch' for r in rows)} batched prefill passes.")

        print(f"\nB=1 served == bench, batching enabled: {'PASS' if gate('B=1 serve', identity) else 'FAIL'}.")
        print(f"Quiet setup unchanged, launches unthrottled: {'PASS' if gate('quiet', quiet) else 'FAIL'}.\n")
        for host in ("a", "b"):
            gate(f"memory {host}", lambda host=host: memory_min(session, host))
        for arm in (*arms, "B-warmup", "on-1-trace"):
            run = f"serve-{arm}"
            ends = gate(f"rank agreement {arm}", lambda: rank_agreement(run_file(run, 0, "log"), run_file(run, 1, "log")))
            if ends:
                print(f"- {arm}: {len(ends)} equal rank sequence digests.")
        gate("trace cell", trace)
        prefill_tables(session, arms, gate)

    status = bool(failed or (bucket_failed and not gates_only))
    scope = "Session-stopping gates: " if gates_only else ""
    print(f"\n{scope}**{'FAIL' if status else 'PASS'}**")
    for name, detail in failed:
        print(f"- {name}: {detail}")
    return int(status)


def prefill_tables(session, arms, gate):
    files = [(arm, arrivals) for arm in arms for arrivals in ("closed", "burst")]
    matrices = {(arm, a): gate(f"{arm}/{a} client", lambda: jsonl(session / f"client-{arm}-{a}.jsonl")) for arm, a in files}
    values = {}
    print("\n### Arrival sweep\n")
    print("Gap = steady cycle rate (2026-12-05; lower bounds for GSM8K and thinking) minus served p50, B=6 only.\n")
    print("| Set | B | Arrivals | Pass | p50 tok/s/stream | Aggregate tok/s | TTFT p50 ms | TTFT p90 ms | Gap to steady |")
    print("|---|---:|---|---|---:|---:|---:|---:|---:|")
    for kind in SETS:
        for batch in ARRIVAL_BATCHES:
            for arm, a in files:
                rows = matrices[arm, a]
                if rows is None:
                    continue
                point = gate(f"{arm}/{kind} B={batch}/{a}", lambda: arrival_metrics(rows, kind, batch, a))
                if point:
                    rate, _, ttft50, ttft90, total = point
                    values[kind, batch, a, arm] = rate, total, ttft50, ttft90
                    gap = f"{STEADY_B6[kind] - rate:+.1f}" if batch == 6 else "—"
                    print(f"| {kind} | {batch} | {a} | {arm} | {rate:.1f} | {total:.1f} | {ttft50:.1f} | {ttft90:.1f} | {gap} |")

    print("\n### Candidate on − off\n")
    print("Mean of the two paired differences [individual paired range]. Spread is the absolute repeat difference for off/on.\n")
    print("| Set | B | Arrivals | Δ p50 tok/s/stream | Δ aggregate tok/s | Δ TTFT p50 ms | Δ TTFT p90 ms |")
    print("|---|---:|---|---|---|---|---|")
    for kind in SETS:
        for batch in ARRIVAL_BATCHES:
            for a in ("closed", "burst"):
                points = [values.get((kind, batch, a, arm)) for arm in PREFILL_PASSES[1:]]
                if all(p is not None for p in points):
                    cells = []
                    for off1, on1, off2, on2 in zip(*points):
                        first, second = on1 - off1, on2 - off2
                        cells.append(f"{(first + second) / 2:+.1f} [{min(first, second):+.1f}, {max(first, second):+.1f}]; "
                                     f"spread {abs(off1 - off2):.1f}/{abs(on1 - on2):.1f}")
                    print(f"| {kind} | {batch} | {a} | " + " | ".join(cells) + " |")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("args", nargs="+", metavar="ARG",
                        help="SESSION | dspark SESSION [REFERENCE-CLIENT] | prefill SESSION | compare SESSION | "
                             "serve-keys CONFIG DSPARK|default [PREFILL|default [ROWS|default]] | "
                             "serve-overlay CONFIG OVERLAY | quiet-config CONFIG | memory-floor SESSION | self-test")
    args = parser.parse_args().args
    try:
        if args == ["self-test"]:
            self_test()
        elif len(args) in (3, 4, 5) and args[0] == "serve-keys":
            serve_keys(Path(args[1]), *args[2:])
        elif len(args) == 3 and args[0] == "serve-overlay":
            serve_overlay(Path(args[1]), Path(args[2]))
        elif len(args) == 2 and args[0] == "quiet-config":
            print(json.dumps(quiet_config(Path(args[1]))))
        elif len(args) == 2 and args[0] == "memory-floor":
            recent_memory(Path(args[1]))
        elif len(args) == 2 and args[0] == "memory-ready":
            return 0 if recent_memory(Path(args[1])) >= 48 else 1
        elif len(args) == 2 and args[0] in ("prefill", "prefill-gates"):
            return prefill_report(Path(args[1]), gates_only=args[0] == "prefill-gates")
        elif len(args) == 2 and args[0] == "compare":
            return compare_report(Path(args[1]))
        elif len(args) in (2, 3) and args[0] == "dspark":
            return dspark_report(Path(args[1]), Path(args[2]) if len(args) == 3 else None)
        elif len(args) == 1:
            return report(Path(args[0]))
        else:
            parser.error("invalid arguments")
    except (ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
