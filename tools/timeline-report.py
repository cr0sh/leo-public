#!/usr/bin/env python3
"""Render bounded, rank-local timeline captures; run --self-test for synthetic checks.

Input directories contain native-timeline.jsonl, probe-timeline.jsonl and/or
serve-timeline.jsonl. Timestamps are integer nanoseconds on local mach uptime.
Only verified command-buffer timestamps can be compared with host timestamps.
"""
import argparse
import html
import heapq
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

FILES = ("native-timeline.jsonl", "probe-timeline.jsonl", "serve-timeline.jsonl")
TRANSPORT = ("tpc_encode", "tpc_doorbell", "tpc_post", "tpc_send_cqe", "tpc_recv_cqe")


def load(directory, rank, max_input):
    events = []
    for filename in FILES:
        path = Path(directory) / filename
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                if len(events) >= max_input:
                    raise ValueError("rank %d exceeds --max-input" % rank)
                try:
                    e = json.loads(line)
                    if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                        raise ValueError("expected event object with name")
                    for key in ("start_ns", "end_ns", "id", "bytes", "aux"):
                        if not isinstance(e.get(key), int) or isinstance(e[key], bool):
                            raise ValueError("%s must be an integer" % key)
                    if e["start_ns"] < 0 or e["end_ns"] < e["start_ns"]:
                        raise ValueError("invalid interval")
                    e = dict(e, rank=rank, source=filename)
                    events.append(e)
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    raise ValueError("%s:%d: %s" % (path, line_no, exc)) from exc
    validate_native(events, rank)
    name_ops(events)
    return events


def name_ops(events):
    """Give the native rows that name a primitive, pipeline or phase by id its name (key "op"; "?" when missing)."""
    names = {e["id"]: e.get("op") for e in events if e["name"] == "gpu_op_name" and e["source"] == FILES[0]}
    for e in events:
        if e["source"] == FILES[0] and e["name"] in ("gpu_op", "gpu_dispatch", "host_phase"):
            key = "kernel" if e["name"] == "gpu_dispatch" else "aux"
            e["op"] = names.get(e[key]) or "?"


def validate_native(events, rank):
    native = [e for e in events if e["source"] == FILES[0]]
    if any(e["name"] == "timeline_limit" for e in native):
        raise ValueError("rank %d native timeline reached capture limit; refusing incomplete capture" % rank)
    if any(e["name"] == "timeline_overflow" for e in native):
        raise ValueError("rank %d native timeline overflowed; capture is incomplete" % rank)
    ends = [e for e in native if e["name"] == "timeline_end"]
    if ends and ends[-1]["aux"] != 0:
        raise ValueError("rank %d native timeline dropped events; capture is incomplete" % rank)
    if any(e["name"] == "timeline_start" for e in native) and not ends:
        raise ValueError("rank %d native timeline is not finalized" % rank)


def transport_index(events):
    result = {}
    for e in events:
        if e["name"] not in TRANSPORT:
            continue
        key = (e["id"], e["name"])
        if key in result:
            raise ValueError("duplicate transport event %s: sequence IDs must be unique within a capture" % (key,))
        result[key] = e
    return result


class ClockInconsistent(ValueError):
    """Valid handshakes have no shared constant-offset interval."""


def alignment(a, b, window=1000, from_ns=None, to_ns=None):
    ai, bi = transport_index(a), transport_index(b)
    def ids(index, name):
        return {seq for seq, n in index if n == name}
    # Incomplete or mismatched handshakes cannot safely establish an offset.
    sets = [ids(ai, "tpc_post"), ids(ai, "tpc_recv_cqe"),
            ids(bi, "tpc_post"), ids(bi, "tpc_recv_cqe")]
    if not any(sets):
        return None, []
    if from_ns is None:
        if not all(s == sets[0] for s in sets):
            raise ValueError("mismatched post/recv sequence IDs across ranks; capture incomplete or unrelated")
        seqs = sorted(sets[0])
    else:
        # Select using rank 0 only; peer timestamps are not aligned yet.
        seqs = sorted(s for s in sets[0] if from_ns <= ai[s, "tpc_post"]["start_ns"] <= to_ns)
        if not seqs:
            raise ValueError("no rank 0 transport posts in alignment window")
        if any(s not in group for group in sets[1:] for s in seqs):
            raise ValueError("mismatched post/recv sequence IDs in alignment window")
    for s in seqs:
        if (ai[s, "tpc_post"]["start_ns"] - bi[s, "tpc_recv_cqe"]["end_ns"] >
                ai[s, "tpc_recv_cqe"]["end_ns"] - bi[s, "tpc_post"]["start_ns"]):
            raise ValueError("impossible causality for sequence %s; malformed or mismatched handshake" % s)
    def interval(group):
        lower = max(ai[s, "tpc_post"]["start_ns"] - bi[s, "tpc_recv_cqe"]["end_ns"] for s in group)
        upper = min(ai[s, "tpc_recv_cqe"]["end_ns"] - bi[s, "tpc_post"]["start_ns"] for s in group)
        if lower > upper:
            raise ClockInconsistent("no common constant offset: drift or unrelated handshakes")
        return lower, upper
    bounds = interval(seqs)
    windows = [(group[0], group[-1], *interval(group)) for group in
               (seqs[i:i + window] for i in range(0, len(seqs), window))]
    return bounds, windows


def summarize(values):
    if not values:
        return "—"
    return "%d / %.3f / %.3f / %.3f" % (len(values), min(values) / 1e6,
                                           statistics.median(values) / 1e6, max(values) / 1e6)


def zero_gpu_span(e):
    return (e["name"] in ("gpu_command_buffer", "metal_kernel_schedule")
            and e["start_ns"] == e["end_ns"] == 0)


def report(a, b, bounds, windows, from_ns=None, to_ns=None, clock_warning=None):
    lines = ["# Timeline analysis", "", "Durations are milliseconds; timestamps use local mach uptime. "
             "Capture and profiling may perturb execution.", "", "## Clock alignment", ""]
    if from_ns is not None:
        lines += ["Alignment and export are local to rank 0 window [%d, %d] ns; "
                  "the midpoint is not applied to other times. Export omits events crossing the window boundary. Event duration tables cover the entire capture." % (from_ns, to_ns), ""]
    if clock_warning:
        lines += ["**Alignment unavailable:** %s. Rank-local visuals are independently zero-based, not comparable; "
                  "use --from-ns and --to-ns to select a short rank 0 window. The cause could be drift or unrelated handshakes." % clock_warning, ""]
    if bounds is None:
        if not clock_warning:
            lines.append("No matched transport handshakes: cross-rank alignment and skew are unavailable.")
    else:
        lo, hi = bounds
        lines += ["Add to rank 1: causality interval [%d, %d] ns; midpoint %.1f ns, uncertainty ±%.1f ns." %
                  (lo, hi, (lo + hi) / 2, (hi - lo) / 2),
                  "The midpoint is a display convention, not evidence of symmetric latency. Receive CQE is host reap time, not wire arrival.",
                  "", "| Sequence window | Offset interval (ns) |", "|---|---|"]
        lines += ["| %s–%s | [%s, %s] |" % w for w in windows]
        lines += ["", "Window intervals must share a common offset for a constant-clock overlay; "
                  "their width limits drift detection. Consistency does not prove absence of drift."]
    lines += ["", "## Event durations", ""]
    for rank, events in enumerate((a, b)):
        lines.append("Rank %d: %d zero-timestamp GPU spans omitted (no reported GPU interval)." %
                     (rank, sum(1 for e in events if zero_gpu_span(e))))
    lines += ["", "| Rank | Source | Case / collective | Event | count / min / median / max (ms) |", "|---|---|---|---|---|"]
    for rank, events in enumerate((a, b)):
        groups = defaultdict(list)
        for e in events:
            if zero_gpu_span(e):
                continue
            case = "%s / %s" % (e.get("batch_case", "—"), e.get("collective", "—"))
            if e["name"] == "gpu_op":
                case = "op %s" % e.get("op", "?")
            elif e["name"] in ("gpu_dispatch", "host_phase"):
                case = e.get("op", "?")
            elif e["name"] == "serve_apply_decode":
                case = "decode / %s rows" % e["bytes"]
            elif e["name"].startswith("serve_apply_"):
                case = e["name"].removeprefix("serve_apply_") if sys.version_info >= (3, 9) else e["name"][12:]
            groups[(e["source"], case, e["name"])].append(e["end_ns"] - e["start_ns"])
        for (source, case, name), values in sorted(groups.items()):
            lines.append("| %d | %s | %s | %s | %s |" % (rank, source, case.replace("|", "\\|"), name.replace("|", "\\|"), summarize(values)))
    lines += ["", "## Probe completion intervals", "", "Consecutive resolved-step completion spacing by case and collective; includes warmup if captured. "
              "This is pipeline throughput spacing, not a single step's end-to-end latency. "
              "TP and Identity execute different activations, routes and caches.", "",
              "| Rank | Case | Collective | count / min / median / max (ms) |", "|---|---|---|---|"]
    for rank, events in enumerate((a, b)):
        groups = defaultdict(list)
        for e in events:
            if e["name"] == "batch.resolve":
                groups[(str(e.get("batch_case", "—")), str(e.get("collective", "—")))].append(e)
        for (case, collective), rows in sorted(groups.items()):
            rows.sort(key=lambda e: e["end_ns"])
            values = [y["end_ns"] - x["end_ns"] for x, y in zip(rows, rows[1:]) if y["id"] == x["id"] + 1]
            lines.append("| %d | %s | %s | %s |" % (rank, case.replace("|", "\\|"), collective.replace("|", "\\|"), summarize(values)))
    lines += ["", "## Transport", "", "| Rank | Measurement | count / min / median / max (ms) |", "|---|---|---|"]
    indexes = [transport_index(a), transport_index(b)]
    for rank, index in enumerate(indexes):
        seqs = sorted({s for s, _ in index})
        for title, start, end, endfield in [("post span", "tpc_post", "tpc_post", "end_ns"),
                                             ("local post start to recv reap", "tpc_post", "tpc_recv_cqe", "end_ns"),
                                             ("doorbell to send reap", "tpc_doorbell", "tpc_send_cqe", "end_ns")]:
            values = [index[s, end][endfield] - index[s, start]["start_ns"] for s in seqs
                      if (s, start) in index and (s, end) in index]
            lines.append("| %d | %s | %s |" % (rank, title, summarize(values)))
    if bounds is not None:
        ai, bi = indexes
        seqs = sorted(s for s, n in ai if n == "tpc_post" and
                      (from_ns is None or from_ns <= ai[s, n]["start_ns"] <= to_ns))
        raw = [bi[s, "tpc_post"]["start_ns"] - ai[s, "tpc_post"]["start_ns"] for s in seqs]
        mid = (bounds[0] + bounds[1]) / 2
        lines += ["", "Signed post skew (rank 1 minus rank 0), midpoint-aligned: %s; each value has offset uncertainty ±%.1f ns." %
                  (summarize([v + mid for v in raw]), (bounds[1] - bounds[0]) / 2)]
    lines += ["", "## Interpretation limits", "", "- Command-buffer spans are active envelopes, not kernel execution or GPU busy time. "
              "Busy/idle within an envelope is unknown; an overlay requires the native clock-domain verification test.",
              "- Doorbell-to-CQE is not a bound on GPU wait and is not exposed collective cost. "
              "No per-kernel occupancy, ALU, DRAM traffic or link saturation is inferred here.",
              "- Whole-step TP minus Identity is an empirical comparator, not an exact decomposition: "
              "activations differ and expert routes and caches can diverge.",
              "- Event durations can overlap and must not be added as exclusive costs. "
              "Unknown gaps are unattributed, not GPU idle.", ""]
    return "\n".join(lines)


def export(events, bounds, rank, view, limit, from_ns=None, to_ns=None):
    offset = (bounds[0] + bounds[1]) / 2 if bounds else 0
    selected = [e for e in events if (rank == "both" or e["rank"] == int(rank)) and
                (view == "all" or view in e["name"] or view in e["source"]) and
                not e["name"].startswith("timeline_") and
                not zero_gpu_span(e) and
                (from_ns is None or e["start_ns"] + (offset if e["rank"] == 1 and bounds else 0) >= from_ns) and
                (to_ns is None or e["end_ns"] + (offset if e["rank"] == 1 and bounds else 0) <= to_ns)]
    selected.sort(key=lambda e: (e["start_ns"], e["rank"], e["name"]))
    if len(selected) > limit:
        raise ValueError("selection has %d events, exceeds --limit; narrow --rank/--view" % len(selected))
    # Without a verified alignment, each rank is independently zero-based and explicitly labelled.
    origins = {r: min((e["start_ns"] for e in selected if e["rank"] == r), default=0) for r in (0, 1)}
    offset = (bounds[0] + bounds[1]) / 2 if bounds else 0
    base = min(origins[0], origins[1] + offset) if bounds and all(any(e["rank"] == r for e in selected) for r in (0, 1)) else None
    def ts(e):
        return e["start_ns"] + (offset if e["rank"] == 1 and bounds else 0) - (base if base is not None else origins[e["rank"]] + (offset if e["rank"] == 1 and bounds else 0))
    trace = []
    lanes = defaultdict(list)
    next_tid = 1
    for e in selected:
        key = (e["rank"], e["source"], e["name"])
        heap = lanes[key]
        if heap and heap[0][0] <= e["start_ns"]:
            _, tid = heapq.heappop(heap)
        else:
            tid = next_tid
            next_tid += 1
        heapq.heappush(heap, (e["end_ns"], tid))
        row = {"name": e["name"], "cat": e["source"], "pid": e["rank"],
               "tid": tid, "ts": ts(e) / 1000,
               "args": {k: v for k, v in e.items() if k not in ("name", "start_ns", "end_ns", "rank", "source")}}
        if e["end_ns"] == e["start_ns"]:
            row.update(ph="i", s="t")
        else:
            row.update(ph="X", dur=(e["end_ns"] - e["start_ns"]) / 1000)
        trace.append(row)
    max_t = max((ts(e) + e["end_ns"] - e["start_ns"] for e in selected), default=1) or 1
    height = 80 + 32 * len(FILES) * 2
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="%d" viewBox="0 0 1200 %d">' % (height, height),
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="10" y="20" font-size="13">%s; GPU clock requires verification</text>' % ("Midpoint-aligned; uncertainty in report" if bounds else "Ranks independently zero-based; not aligned")]
    colors = ("#386cb0", "#7fc97f", "#fdc086")
    for r in (0, 1):
        for i, source in enumerate(FILES):
            y = 45 + (r * len(FILES) + i) * 32
            svg.append('<text x="5" y="%d" font-size="10">R%d %s</text>' % (y + 10, r, source.split("-")[0]))
    for e in selected:
        i = FILES.index(e["source"])
        y = 45 + (e["rank"] * len(FILES) + i) * 32
        x = 100 + 1080 * ts(e) / max_t
        width = max(1, 1080 * (e["end_ns"] - e["start_ns"]) / max_t)
        label = html.escape("%s id=%s" % (e["name"], e["id"]))
        svg.append('<rect x="%.2f" y="%d" width="%.2f" height="16" fill="%s"><title>%s</title></rect>' % (x, y, width, colors[i], label))
    svg.append('</svg>')
    return {"traceEvents": trace, "displayTimeUnit": "ns", "otherData": {"clock_note": "Cross-rank offset is bounded, not known; GPU overlay requires native clock verification. Without alignment ranks are independently zero-based."}}, "\n".join(svg) + "\n"


def self_test():
    def event(rank, name, seq, start, end=None):
        return dict(rank=rank, name=name, id=seq, start_ns=start, end_ns=start if end is None else end,
                    bytes=10, aux=0, source=FILES[0])
    a = [event(0, "tpc_post", 1, 1000, 1010), event(0, "tpc_recv_cqe", 1, 1130)]
    b = [event(1, "tpc_post", 1, 600, 610), event(1, "tpc_recv_cqe", 1, 730)]
    bounds, windows = alignment(a, b, 1)
    assert bounds == (270, 530) and bounds[0] <= 400 <= bounds[1]
    trace, svg = export(a + b, bounds, "both", "all", 10)
    assert len(trace["traceEvents"]) == 4 and svg.startswith('<svg') and windows
    try:
        alignment(a, b[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("missing receive accepted")
    bad = [event(1, "tpc_post", 1, 2000), event(1, "tpc_recv_cqe", 1, 100)]
    try:
        alignment(a, bad)
    except ValueError:
        pass
    else:
        raise AssertionError("inconsistent clock accepted")
    drifting_a = a + [event(0, "tpc_post", 2, 10000), event(0, "tpc_recv_cqe", 2, 10020)]
    drifting_b = b + [event(1, "tpc_post", 2, 8000), event(1, "tpc_recv_cqe", 2, 8020)]
    try:
        alignment(drifting_a, drifting_b, 1)
    except ClockInconsistent:
        assert "Alignment unavailable" in report(drifting_a, drifting_b, None, [], clock_warning="drift")
        pass
    else:
        raise AssertionError("disjoint drift windows accepted")
    local, _ = alignment(drifting_a, drifting_b, 1, 9990, 10010)
    assert local == (1980, 2020)
    assert "local to rank 0 window" in report(drifting_a, drifting_b, local, [], 9990, 10010)
    try:
        alignment(drifting_a, drifting_b[:-1], 1, 9990, 10010)
    except ValueError:
        pass
    else:
        raise AssertionError("missing window-local receive accepted")
    assert any(e["ph"] == "i" for e in trace["traceEvents"])
    assert len(export(a + b, bounds, "0", "tpc_post", 10)[0]["traceEvents"]) == 1
    overlap = [event(0, "same", 1, 100, 200), event(0, "same", 2, 150, 250),
               event(0, "same", 3, 250, 300), event(0, "other", 4, 150, 250)]
    lanes = export(overlap, None, "both", "all", 10)[0]["traceEvents"]
    assert lanes[0]["tid"] != lanes[1]["tid"]
    assert len({row["tid"] for row in lanes}) == 3
    for x, y in zip(lanes, lanes[1:]):
        if x["tid"] == y["tid"]:
            assert x["ts"] + x.get("dur", 0) <= y["ts"]
    zero = event(0, "gpu_command_buffer", 2, 0)
    assert len(export(a + b + [zero], bounds, "both", "all", 10)[0]["traceEvents"]) == 4
    assert "1 zero-timestamp GPU spans omitted" in report(a + [zero], b, bounds, windows)
    named = [dict(event(0, "gpu_op_name", 3, 50), op="Concatenate"), dict(event(0, "gpu_op", 7, 60, 70), aux=3),
             dict(event(0, "gpu_op", 7, 70, 80), aux=4), event(0, "gpu_fence_update", 7, 80)]
    name_ops(named)
    assert [e.get("op") for e in named] == ["Concatenate", "Concatenate", "?", None]
    assert "op Concatenate | gpu_op | 1 /" in report(named, [], None, [])
    named.append(dict(event(0, "gpu_dispatch", 7, 71), kernel=3))
    name_ops(named)
    assert named[-1]["op"] == "Concatenate"
    probe = [dict(event(0, "batch.resolve", i, t), batch_case="batch/4/base", collective="tp")
             for i, t in ((0, 100), (1, 200))]
    assert "batch/4/base | tp | 1 /" in report(probe, [], None, [])
    start = event(0, "timeline_start", 0, 10)
    old = dict(event(0, "timeline_end", 0, 20), aux=1)
    last = event(0, "timeline_end", 0, 30)
    validate_native([start, old, last], 0)
    for events in ([start, last, old], [start, last, event(0, "timeline_limit", 0, 25)],
                   [start, last, event(0, "timeline_overflow", 0, 25)]):
        try:
            validate_native(events, 0)
        except ValueError:
            pass
        else:
            raise AssertionError("incomplete native capture accepted")
    print("self-test passed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rank0")
    p.add_argument("--rank1")
    p.add_argument("--out")
    p.add_argument("--rank", choices=("0", "1", "both"), default="both")
    p.add_argument("--view", default="all", help="event name or source substring (default: all)")
    p.add_argument("--limit", type=int, default=20000, help="maximum exported events")
    p.add_argument("--from-ns", type=int, help="rank 0 alignment/export window start; requires --to-ns")
    p.add_argument("--to-ns", type=int, help="rank 0 alignment/export window end; requires --from-ns")
    p.add_argument("--max-input", type=int, default=1000000, help="maximum input events per rank (default 1M; for large captures try 4000000 or more, subject to memory)")
    p.add_argument("--window", type=int, default=1000, help="sequences per clock consistency window")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if not all((args.rank0, args.rank1, args.out)) or min(args.limit, args.max_input, args.window) < 1:
        p.error("--rank0, --rank1, --out and positive limits are required")
    a, b = load(args.rank0, 0, args.max_input), load(args.rank1, 1, args.max_input)
    if not a and not b:
        raise ValueError("no input events found")
    if (args.from_ns is None) != (args.to_ns is None):
        p.error("--from-ns and --to-ns must be supplied together")
    if args.from_ns is not None and args.from_ns > args.to_ns:
        p.error("--from-ns must not exceed --to-ns")
    clock_warning = None
    try:
        bounds, windows = alignment(a, b, args.window, args.from_ns, args.to_ns)
    except ClockInconsistent as exc:
        if args.from_ns is not None:
            raise
        bounds, windows = None, []
        clock_warning = str(exc)
        print("timeline-report: %s; using rank-local unaligned views" % exc, file=sys.stderr)
    trace, svg = export(a + b, bounds, args.rank, args.view, args.limit, args.from_ns, args.to_ns)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report(a, b, bounds, windows, args.from_ns, args.to_ns, clock_warning), encoding="utf-8")
    (out / "timeline.json").write_text(json.dumps(trace, separators=(",", ":")) + "\n", encoding="utf-8")
    (out / "timeline.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        print("timeline-report: %s" % error, file=sys.stderr)
        sys.exit(1)
