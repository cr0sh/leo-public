#!/usr/bin/env python3
"""The first command buffer of each DSpark verify (the Engram gate), per cycle and rank; run --self-test.

A verify starts its Engram work (engram_hash, then engram_rows, on MLX's CPU stream) once the first command buffer
it commits has released that stream: the first hash starts a few microseconds from the buffer's GPU end. In a
LEO_TIMELINE=1 capture of both ranks (a served run, or a bench run without serve rows) this finds that buffer in every
verify and reports per rank, and as rank 1 minus rank 0 with the clocks aligned by tools/timeline-report.py's
handshake alignment:

- the gate: dispatches, commit, GPU start and end, Metal's kernel scheduling span, the part of its GPU span that no
  other buffer overlaps, and the transport doorbells and JACCL receive reaps inside it;
- what its GPU end follows: the latest JACCL all_gather or all_sum end, and the latest GPU end of the buffers
  committed before it in the cycle;
- with the opt-in per-buffer rows (gpu_op, gpu_fence_wait, gpu_event_wait, gpu_encoder_wait, gpu_fence_update and
  their CPU counterparts): its primitives, and each wait it encodes resolved to the time it was released;
- the critical-path estimate: rank 0's wait at the first transport sum after the Engram rows (its doorbell to the
  peer message's receive reap), and how much of rank 1's lag there rank 0 waits out, against the cycle's length.

Splits: by dispatch count, op list, Engram rows (id: rows hashed) and, when the cycles map one to one onto the rank
0 log's dspark_request traces, by depth, R and context-copy cycles. Medians with p10/p90. The cost figures are
estimates from host stamps, not an A/B measurement.

Usage:
  tools/verify-gate-report.py --rank0 RUN/rank0 --rank1 RUN/rank1 [--out report.md] [--cycles-out cycles.jsonl]
  tools/verify-gate-report.py --self-test
"""
import argparse
import bisect
import importlib.util
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

NATIVE, SERVE = "native-timeline.jsonl", "serve-timeline.jsonl"
GPU_MARKS = ("gpu_fence_wait", "gpu_fence_update", "gpu_event_wait", "gpu_event_signal", "gpu_encoder_wait",
             "gpu_encoder_end")
CPU_MARKS = ("cpu_fence_set", "cpu_fence_wait", "cpu_event_wait", "cpu_event_signal")
ENGRAM = ("engram_hash", "engram_hash_math", "engram_hash_advice", "engram_hash_pages", "engram_rows",
          "engram_rows_advice", "engram_rows_pages", "engram_rows_copy")
KEEP = {"gpu_commit", "gpu_command_buffer", "metal_kernel_schedule", "gpu_completed", "jaccl_all_gather",
        "jaccl_all_sum", "jaccl_recv_cqe", "tpc_doorbell", "tpc_post", "tpc_recv_cqe", "engram_rows", "gpu_op",
        "gpu_op_name", "timeline_limit", "timeline_overflow", "serve_apply_decode", "serve_apply_prefill",
        *GPU_MARKS, *CPU_MARKS, *ENGRAM}
GROUP_NS = 2_000_000  # Engram rows of one verify start within this of the first
GATE_TOL_NS = 150_000  # the gate's GPU end lies within this of the first hash's start
NEAR_NS = 50_000  # a collective or buffer ending this far after the gate's GPU end still counts as before it
PRIOR_NS = 5_000_000  # buffers committed this long before the gate are its candidate producers
MAX_SPACING_MS = 200.0  # longer verify spacing (bench captures) is a gap between requests, not a cycle
US = 1e3


def timeline_report():
    spec = importlib.util.spec_from_file_location("timeline_report", Path(__file__).with_name("timeline-report.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Rank:
    """One rank's rows, indexed for the per-cycle queries."""

    def __init__(self):
        self.commit, self.cb, self.ks, self.done = {}, {}, {}, {}
        self.coll, self.jrecv, self.rows = [], [], []
        self.db, self.rc, self.post = {}, {}, {}
        self.ops, self.marks, self.names = defaultdict(list), defaultdict(list), {}
        self.cpu = defaultdict(lambda: defaultdict(list))
        self.engram = defaultdict(list)
        self.decode, self.prefill, self.limit, self.overflow = [], [], None, 0

    def add(self, e):
        n, t0, t1, i, b, a = e["name"], e["start_ns"], e["end_ns"], e["id"], e["bytes"], e["aux"]
        if n in ENGRAM:
            self.engram[n].append((t0, t1, i, b, a))
        if n == "gpu_commit":
            self.commit[i] = (t0, a, b)
        elif n == "gpu_command_buffer":
            if t0 or t1:
                self.cb[i] = (t0, t1)
        elif n == "metal_kernel_schedule":
            if t0 or t1:
                self.ks[i] = (t0, t1)
        elif n == "gpu_completed":
            self.done[i] = t0
        elif n in ("jaccl_all_gather", "jaccl_all_sum"):
            self.coll.append((t1, t0, n[6:]))
        elif n == "jaccl_recv_cqe":
            self.jrecv.append(t0)
        elif n == "tpc_doorbell":
            self.db[i] = t0
        elif n == "tpc_recv_cqe":
            self.rc[i] = t1
        elif n == "tpc_post":
            self.post[i] = t0
        elif n == "engram_rows":
            self.rows.append((t0, t1, i))
        elif n == "gpu_op":
            self.ops[i].append((t0, a, b))
        elif n == "gpu_op_name":
            self.names[i] = str(e.get("op", i))
        elif n in GPU_MARKS:
            self.marks[i].append((t0, n, b, a))
        elif n in CPU_MARKS:
            self.cpu[n][i].append((t0, t1, b))
        elif n == "timeline_limit":
            self.limit = t0 if self.limit is None else min(self.limit, t0)
        elif n == "timeline_overflow":
            self.overflow += a
        elif n == "serve_apply_decode":
            self.decode.append((t0, t1))
        elif n == "serve_apply_prefill":
            self.prefill.append(t0)

    def index(self):
        cut = self.limit if self.limit is not None else math.inf
        self.rows = sorted(r for r in self.rows if r[1] < cut)
        for name in ENGRAM:
            self.engram[name] = sorted(e for e in self.engram[name] if e[1] < cut)
        self.engram_starts = {n: [e[0] for e in rows] for n, rows in self.engram.items()}
        self.decode = sorted(d for d in self.decode if d[1] < cut)
        self.prefill.sort()
        self.coll.sort()
        self.coll_end = [c[0] for c in self.coll]
        self.jrecv.sort()
        self.ends = sorted((ge, i) for i, (gs, ge) in self.cb.items())
        self.end_t = [x[0] for x in self.ends]
        self.commits = sorted((t, i) for i, (t, _, _) in self.commit.items())
        self.commit_t = [x[0] for x in self.commits]
        self.bells = sorted((t, s) for s, t in self.db.items())
        self.bell_t = [x[0] for x in self.bells]
        for name in self.cpu:
            for rows in self.cpu[name].values():
                rows.sort()
        for rows in self.ops.values():
            rows.sort(key=lambda r: r[0])
        # GPU event signals take effect when their buffer ends.
        self.gpu_signal = defaultdict(list)
        for i, marks in self.marks.items():
            for _, name, b, a in marks:
                if name == "gpu_event_signal" and i in self.cb:
                    self.gpu_signal[a].append((self.cb[i][1], b))
        for rows in self.gpu_signal.values():
            rows.sort()
        return self

    def signals(self, name, key):
        return [(t0, value) for t0, _, value in self.cpu[name].get(key, ())]


def engram_profile(r, name, parent):
    """CPU phase stamps inside the selected hash or row-read interval."""
    lo, hi, _, _, cpu = parent
    def inside(kind):
        a = bisect.bisect_left(r.engram_starts[kind], lo)
        b = bisect.bisect_right(r.engram_starts[kind], hi)
        return [e for e in r.engram[kind][a:b] if e[1] <= hi]
    child = inside(name + ("_math" if name == "engram_hash" else "_copy"))
    if len(child) != 1:
        return None
    t, end, _, _, phase_cpu = child[0]
    page_rows = {(a, b): (pages, samples, resident) for a, b, pages, samples, resident in inside(name + "_pages")}
    advice = {}
    for a, b, tensor, calls, advice_cpu in inside(name + "_advice"):
        pages, samples, resident = page_rows.get((a, b), (0, 0, 0))
        advice[tensor] = dict(wall=b - a, cpu=advice_cpu, calls=calls, pages=pages, samples=samples, resident=resident)
    return dict(wall=hi - lo, cpu=cpu, phase_wall=end - t, phase_cpu=phase_cpu, advice=advice)


def load(directory):
    r = Rank()
    for filename in (NATIVE, SERVE):
        path = Path(directory) / filename
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if line.startswith('{"name":"'):
                    name = line[9:line.find('"', 9)]
                    if name not in KEEP:
                        continue
                elif not line.strip():
                    continue
                try:
                    e = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError("%s:%d: %s" % (path, line_no, exc)) from exc
                if e.get("name") in KEEP:
                    r.add(e)
    return r.index()


def dspark_traces(log):
    """The rank log's dspark_request cycles in order: (depth, R, accepted, ms, copy)."""
    out = []
    if not log or not Path(log).exists():
        return out
    with open(log, encoding="utf-8", errors="replace") as f:
        for line in f:
            i = line.find('{"event":"dspark_request"')
            if i < 0:
                continue
            d = json.loads(line[i:])
            conf = d.get("conf") or [[]] * len(d["trace"])
            for t, c in zip(d["trace"], conf):
                out.append(dict(depth=t[0], R=t[1], accepted=t[2], ms=t[3], copy=t[0] > 1 and not c))
    return out


def align(r0, r1, window=1000):
    """Offset (add to rank 1 times) as a function of rank 0 time, from timeline-report's handshake alignment over
    the messages both ranks recorded: one offset if one fits the whole capture, else one per window."""
    tr = timeline_report()
    # In rank 0 post order: sequence numbers of the two links are separate spaces, not one time order.
    seqs = sorted(set(r0.post) & set(r0.rc) & set(r1.post) & set(r1.rc), key=lambda s: r0.post[s])
    if not seqs:
        return None, None

    def events(r, ss):
        return ([dict(name="tpc_post", id=s, start_ns=r.post[s], end_ns=r.post[s]) for s in ss] +
                [dict(name="tpc_recv_cqe", id=s, start_ns=r.rc[s], end_ns=r.rc[s]) for s in ss])
    try:
        bounds, _ = tr.alignment(events(r0, seqs), events(r1, seqs), window)
        mid = (bounds[0] + bounds[1]) / 2
        return (lambda t: mid), "one offset, ±%.1f µs" % ((bounds[1] - bounds[0]) / 2 / US)
    except tr.ClockInconsistent:
        pass
    pieces, widths, skipped = [], [], 0
    for k in range(0, len(seqs), window):
        group = seqs[k:k + window]
        try:
            lo, hi = tr.alignment(events(r0, group), events(r1, group), len(group))[0]
        except tr.ClockInconsistent:
            skipped += 1
            continue
        pieces.append((r0.post[group[0]], (lo + hi) / 2))
        widths.append((hi - lo) / 2)
    if not pieces:
        raise ValueError("no clock-alignment window is consistent")
    starts = [p[0] for p in pieces]

    def offset(t):
        return pieces[max(0, bisect.bisect_right(starts, t) - 1)][1]
    drift = (pieces[-1][1] - pieces[0][1]) / ((pieces[-1][0] - pieces[0][0]) or 1) * 1e6
    return offset, "one offset per %d messages in time order (drift %.2f ppm), ±%.1f µs median%s" % (
        window, drift, statistics.median(widths) / US,
        "; %d inconsistent windows skipped" % skipped if skipped else "")


def verifies(r):
    """Groups of Engram rows that start together (one verify), each with its cycle's length in ms (None: unknown)."""
    groups = []
    for row in r.rows:
        if groups and row[0] - groups[-1][0][0] < GROUP_NS:
            groups[-1].append(row)
        else:
            groups.append([row])
    starts = [d[0] for d in r.decode]
    out = []
    for k, g in enumerate(groups):
        t = g[0][0]
        if r.decode:
            j = bisect.bisect_right(starts, t) - 1
            if j < 0 or t > r.decode[j][1]:
                continue  # prefill rows
            ms = (r.decode[j][1] - r.decode[j][0]) / 1e6
        else:
            # Without serve rows the cycle is the spacing from the previous verify (none across a request gap).
            ms = (t - groups[k - 1][0][0]) / 1e6 if k else None
            ms = ms if ms is not None and ms < MAX_SPACING_MS else None
            j = None
        out.append(dict(rows=g, ms=ms, span=j))
    return out


def union_len(spans, a, b):
    total, cur = 0, a
    for x, y in sorted(spans):
        x, y = max(x, cur), min(y, b)
        if y > x:
            total += y - x
            cur = y
    return total


def released(signals, target, before):
    """When a wait for `target` was released by `signals` (time, value) of its key, time-sorted, or None: the latest
    signal of exactly that value at or before `before` (a fence's values count up by one per signal; keys are object
    addresses reused across evals, so an older object's signals are earlier), else the latest reaching it."""
    exact = reach = None
    for t, value in signals:
        if t > before:
            break
        if value == target:
            exact = t
        if value >= target:
            reach = t
    return exact if exact is not None else reach


def gate(r, v):
    """The gate buffer of verify v on rank r, or None."""
    first = v["rows"][0]
    # The verify's first hash: the first one after the row reads before it.
    k = bisect.bisect_left(r.rows, first)
    h = bisect.bisect_left(r.engram_starts["engram_hash"], r.rows[k - 1][1] if k else -math.inf)
    if h == len(r.engram["engram_hash"]) or r.engram["engram_hash"][h][0] > first[0]:
        return None
    E = r.engram["engram_hash"][h][0]
    # Profiled: the last hash before the rows. The first can be the re-hash of a rollback.
    hashed = r.engram["engram_hash"][bisect.bisect_left(r.engram_starts["engram_hash"], first[0]) - 1]
    j = bisect.bisect_left(r.end_t, E - GATE_TOL_NS)
    cands = [r.ends[x] for x in range(j, bisect.bisect_right(r.end_t, E + GATE_TOL_NS))
             if r.ends[x][1] in r.commit and r.commit[r.ends[x][1]][0] < E]
    if not cands:
        return None
    # With the per-buffer rows, the gate is the buffer that releases the CPU stream (a gpu_fence_update).
    releasing = [c for c in cands if any(m[1] == "gpu_fence_update" for m in r.marks.get(c[1], ()))]
    ge, i = min(releasing or cands, key=lambda c: abs(c[0] - E))
    gs = r.cb[i][0]
    tc, ops, nbytes = r.commit[i]
    g = dict(cb=i, ops=ops, bytes=nbytes, commit=tc, gs=gs, ge=ge, span=ge - gs, E=E, rows_id=first[2],
             rows_end=max(x[1] for x in v["rows"]), E_minus_end=E - ge, rows_dur=first[1] - first[0],
             hash_profile=engram_profile(r, "engram_hash", hashed))
    if i in r.ks:
        g["sched"] = r.ks[i][1] - r.ks[i][0]
        g["sched_to_gpu"] = gs - r.ks[i][1]
    g["commit_to_gpu"] = gs - tc
    if i in r.done:
        g["completed_minus_end"] = r.done[i] - ge
    # Buffers committed in the PRIOR_NS before it (by commit time: ids need not follow commit order) that ended by
    # its GPU end: the latest such end is the prior buffer it could be waiting for.
    k = bisect.bisect_left(r.commit_t, tc - PRIOR_NS)
    kc = bisect.bisect_left(r.commit_t, tc)
    prior = [r.cb[x][1] for _, x in r.commits[k:kc] if x in r.cb and x != i and r.cb[x][1] <= ge + NEAR_NS]
    if prior:
        g["prior_end"] = max(prior)
        g["gap_prior"] = ge - g["prior_end"]
    near = [r.cb[x] for _, x in r.commits[max(0, kc - 64):kc + 64] if x in r.cb and x != i]
    g["alone"] = g["span"] - union_len([s for s in near if s[0] < ge and s[1] > gs], gs, ge)
    c = bisect.bisect_right(r.coll_end, ge + NEAR_NS) - 1
    if c >= 0:
        end, start, kind = r.coll[c]
        g.update(coll_end=end, coll_start=start, coll_kind=kind, gap_coll=ge - end, coll_in_flight=end > gs)
    g["doorbells"] = bisect.bisect_right(r.bell_t, ge) - bisect.bisect_left(r.bell_t, gs)
    g["jaccl_recv"] = bisect.bisect_right(r.jrecv, ge + NEAR_NS) - bisect.bisect_left(r.jrecv, gs)
    if r.ops.get(i):
        g["op_list"] = ",".join(r.names.get(a, str(a)) for _, a, _ in r.ops[i])
    waits, releases, fence_sets = Counter(), [], []
    for t, name, b, a in r.marks.get(i, ()):
        rel = None
        if name == "gpu_fence_wait":
            rel = released(r.signals("cpu_fence_set", a), b, ge)
            if rel is not None:
                fence_sets.append(rel)
        elif name == "gpu_event_wait":
            rel = released(sorted(r.signals("cpu_event_signal", a) + r.gpu_signal.get(a, [])), b, ge)
        elif name == "gpu_encoder_wait":
            if b == i:
                # A wait on an earlier encoder of the same buffer: its completion is not observed (only the
                # buffer's own GPU end is), so it gives no release time.
                waits["encoder_wait(same buffer)"] += 1
                continue
            rel = r.cb[b][1] if b in r.cb else None
        elif name == "gpu_fence_update":
            # The CPU-stream waits it releases: same key, target <= its value, returning after the GPU start.
            later = [row[1] for row in r.cpu["cpu_fence_wait"].get(a, ()) if row[2] <= b and row[1] >= gs]
            if later:
                g["cpu_wait_return_minus_end"] = min(later) - ge
            continue
        else:
            continue
        waits[name[4:]] += 1
        if rel is not None:
            releases.append(rel)
    if waits:
        g["waits"] = ",".join("%s×%d" % kv for kv in sorted(waits.items()))
    if releases:
        g["release"] = max(releases)
        g["gap_release"] = ge - g["release"]
    if fence_sets:
        g["fence_set"] = max(fence_sets)
        g["gap_fence_set"] = ge - g["fence_set"]
        if "cpu_wait_return_minus_end" in g:
            # CPU-stream time from the release of the gate's GPU outputs to the fence set the gate waits for.
            g["cpu_release_to_set"] = g["fence_set"] - (ge + g["cpu_wait_return_minus_end"])
    k = bisect.bisect_left(r.engram_starts["engram_rows"], first[0])
    if k < len(r.engram["engram_rows"]) and r.engram["engram_rows"][k][0] == first[0]:
        g["rows_profile"] = engram_profile(r, "engram_rows", r.engram["engram_rows"][k])
    return g


def gate_sum(r, t):
    """The first transport message whose doorbell rings at or after t: (seq, doorbell)."""
    j = bisect.bisect_left(r.bell_t, t)
    return r.bells[j][::-1] if j < len(r.bells) else (None, None)


def analyse(r0, r1, traces, offset):
    v0, v1 = verifies(r0), verifies(r1)
    if offset is None:
        raise ValueError("no matched transport handshakes: the ranks cannot be aligned")
    t1 = [v["rows"][0][0] + offset(v["rows"][0][0]) for v in v1]
    # Map cycles onto the log's traces: the verifies in decode spans, minus each request's anchor cycle.
    anchors = set()
    for p in r0.prefill:
        j = bisect.bisect_left([d[0] for d in r0.decode], p)
        anchors.add(j)
    mapped = traces and r0.decode and r0.limit is None and len(traces) == len([d for k, d in enumerate(r0.decode)
                                                                                if k not in anchors])
    order = {}
    if mapped:
        n = 0
        for k in range(len(r0.decode)):
            if k not in anchors:
                order[k] = n
                n += 1
    cycles, unmapped = [], 0
    for v in v0:
        a = v["rows"][0][0]
        j = bisect.bisect_left(t1, a)
        cand = [x for x in (j - 1, j) if 0 <= x < len(t1)]
        if not cand:
            continue
        x = min(cand, key=lambda x: abs(t1[x] - a))
        if abs(t1[x] - a) > 5_000_000:
            continue
        g0, g1 = gate(r0, v), gate(r1, v1[x])
        c = dict(t=a, r0=g0, r1=g1, cycle_ms=v["ms"])
        if mapped:
            if v["span"] not in order:
                unmapped += 1  # a request's anchor decode, not a verify
                continue
            c.update(traces[order[v["span"]]])
        if g0 and g1:
            o = offset(a)
            for key in ("commit", "gs", "ge", "E", "coll_end", "prior_end", "release", "fence_set", "rows_end"):
                if key in g0 and key in g1:
                    c["d_" + key] = g1[key] + o - g0[key]
            s, bell1 = gate_sum(r1, g1["rows_end"])
            s0, _ = gate_sum(r0, g0["rows_end"])
            c["sum_agree"] = s == s0
            if s is not None and s in r0.db and s in r0.rc:
                c["wait0"] = r0.rc[s] - r0.db[s]
                c["lag_bell"] = bell1 + o - r0.db[s]
                c["cost"] = max(0, min(c["wait0"], c["lag_bell"]))
                c["cost_gate"] = max(0, min(c["cost"], c["d_ge"]))
        cycles.append(c)
    return cycles, bool(mapped), unmapped


def q(values, scale=US):
    v = sorted(x / scale for x in values if x is not None)
    if not v:
        return "—"
    pick = lambda p: v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]
    return "%.1f [%.1f, %.1f]" % (statistics.median(v), pick(0.1), pick(0.9))


def corr(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return "—"
    mx, my = statistics.fmean(p[0] for p in pairs), statistics.fmean(p[1] for p in pairs)
    sxy = sum((x - mx) * (y - my) for x, y in pairs)
    sxx, syy = sum((x - mx) ** 2 for x, _ in pairs), sum((y - my) ** 2 for _, y in pairs)
    return "%.3f (n %d)" % (sxy / math.sqrt(sxx * syy), len(pairs)) if sxx and syy else "—"


def engram_report(cycles):
    lines = []
    for key, title, phase in (("hash_profile", "Last Engram hash before the rows", "Hash math"),
                              ("rows_profile", "First Engram row read", "Copy and scale decode")):
        ranks = [[c[r].get(key) for c in cycles if c[r].get(key)] for r in ("r0", "r1")]
        if not any(ranks):
            continue
        if not lines:
            lines.extend(["", "## Engram CPU work", "",
                          "The verify's last hash before its first row read, and that row read. "
                          "Outer intervals include the residency probes; advice itself does not. "
                          "Residency is sampled before each tensor's advice, weighted by successful samples."])
        lines.extend(["", f"### {title} (rank 0: {len(ranks[0])}, rank 1: {len(ranks[1])} matched)", "",
                      "| Phase | Rank 0 wall / CPU (µs) | Rank 1 wall / CPU (µs) |", "|---|---|---|"])
        def times(group, wall, cpu):
            return f"{q(p[wall] for p in group)} / {q(p[cpu] for p in group)}"
        for label, wall, cpu in (("Total", "wall", "cpu"), (phase, "phase_wall", "phase_cpu")):
            a, b = (times(group, wall, cpu) for group in ranks)
            lines.append(f"| {label} | {a} | {b} |")
        tensors = sorted({t for group in ranks for p in group for t in p["advice"]})
        if tensors:
            lines.extend(["", "| Advice tensor | Rank 0 wall / CPU | Rank 1 wall / CPU | "
                          "Madvise calls / pages (rank 0; rank 1, medians) | Resident / sampled (rank 0; rank 1) |",
                          "|---|---|---|---|---|"])
        for t in tensors:
            groups = [[p["advice"][t] for p in group if t in p["advice"]] for group in ranks]
            a, b = (times(group, "wall", "cpu") for group in groups)
            counts = [f'{statistics.median(p["calls"] for p in g):g} / {statistics.median(p["pages"] for p in g):g}'
                      if g else "—" for g in groups]
            resident = [f'{sum(p["resident"] for p in g)} / {sum(p["samples"] for p in g)}' for g in groups]
            tensor = "scales" if t % 2 else "weights"
            lines.append(f"| Table {t // 2} {tensor} | {a} | {b} | {'; '.join(counts)} | {'; '.join(resident)} |")
    return lines


def report(cycles, mapped, unmapped, note, r0, r1, track_ns):
    both = [c for c in cycles if c["r0"] and c["r1"]]
    lines = ["# Verify gate report", "",
             "The gate is the command buffer whose GPU end is nearest the verify's first engram_hash start. Times in "
             "µs, median [p10, p90]; Δ is rank 1 minus rank 0 after clock alignment (%s). Host stamps; the cost "
             "figures are estimates, not an A/B measurement." % note, "",
             "- verifies: %d on rank 0; gate found on rank 0 %d, rank 1 %d, both %d" %
             (len(cycles), sum(1 for c in cycles if c["r0"]), sum(1 for c in cycles if c["r1"]), len(both)),
             "- cycles mapped onto the rank 0 log's dspark_request traces: %s" %
             ("yes (%d anchor decodes with Engram rows left out)" % unmapped if mapped else "no")]
    for k, r in enumerate((r0, r1)):
        if r.limit is not None:
            lines.append("- rank %d capture hit the event limit: only rows before it are used" % k)
        if r.overflow:
            lines.append("- rank %d dropped %d events (ring overflow): the capture has holes" % (k, r.overflow))
    if not both:
        return "\n".join(lines + ["", "No verify with a gate on both ranks."]) + "\n"
    g = lambda k, key: [c[k].get(key) for c in both]
    rows = [("dispatches", "ops", 1), ("GPU span", "span", US), ("not overlapped by another buffer", "alone", US),
            ("Metal kernel scheduling span", "sched", US), ("scheduling end → GPU start", "sched_to_gpu", US),
            ("commit → GPU start", "commit_to_gpu", US), ("hash start − GPU end", "E_minus_end", US),
            ("engram_rows (first) duration", "rows_dur", US),
            ("completed handler − GPU end", "completed_minus_end", US),
            ("GPU end − last collective end", "gap_coll", US), ("GPU end − last prior buffer end", "gap_prior", US),
            ("GPU end − latest wait release (fence, event, other buffer)", "gap_release", US),
            ("GPU end − latest CPU fence set it waits for", "gap_fence_set", US),
            ("CPU fence wait return − GPU end", "cpu_wait_return_minus_end", US),
            ("CPU fence set − CPU fence wait return (CPU-stream work)", "cpu_release_to_set", US),
            ("transport doorbells in the span", "doorbells", 1), ("JACCL receive reaps in the span", "jaccl_recv", 1)]
    lines += ["", "## The gate, per rank", "", "| | rank 0 | rank 1 |", "|---|---|---|"]
    for title, key, scale in rows:
        a, b = g("r0", key), g("r1", key)
        if any(x is not None for x in a + b):
            lines.append("| %s | %s | %s |" % (title, q(a, scale), q(b, scale)))
    lines += ["", "| Δ (rank 1 − rank 0) | µs |", "|---|---|"]
    for key, title in (("commit", "commit"), ("gs", "GPU start"), ("ge", "GPU end"), ("E", "engram_hash start"),
                       ("coll_end", "last collective end"), ("prior_end", "last prior buffer end"),
                       ("release", "latest wait release"), ("fence_set", "latest CPU fence set"),
                       ("rows_end", "engram_rows end")):
        vals = [c.get("d_" + key) for c in both]
        if any(x is not None for x in vals):
            lines.append("| %s | %s |" % (title, q(vals)))
    agree = [c for c in both if c.get("sum_agree")]
    lines += ["", "Correlation across cycles of Δ GPU end with: Δ last collective end %s; Δ last prior buffer end "
              "%s; Δ latest CPU fence set %s; Δ engram_hash start %s; rank 0's wait at the gate sum %s." %
              (corr([c["d_ge"] for c in both], [c.get("d_coll_end") for c in both]),
               corr([c["d_ge"] for c in both], [c.get("d_prior_end") for c in both]),
               corr([c["d_ge"] for c in both], [c.get("d_fence_set") for c in both]),
               corr([c["d_ge"] for c in both], [c.get("d_E") for c in both]),
               corr([c["d_ge"] for c in agree], [c.get("wait0") for c in agree]))]
    lines.extend(engram_report(both))
    lines += ["", "## What the GPU end follows", "",
              "Share of gates whose GPU end comes 0–%d µs after the event (several can hold at once)." %
              (track_ns / US),
              "", "| rank | last collective end | last prior buffer end | latest wait release | latest CPU fence set | "
              "none of these | n |", "|---|---|---|---|---|---|---|"]
    keys = ("gap_coll", "gap_prior", "gap_release", "gap_fence_set")
    for k in ("r0", "r1"):
        hit = lambda c, key: c[k].get(key) is not None and 0 <= c[k][key] <= track_ns
        n = len(both)
        share = lambda key: "%.1f %%" % (100 * sum(1 for c in both if hit(c, key)) / n)
        none = sum(1 for c in both if not any(hit(c, key) for key in keys))
        lines.append("| %s | %s | %.1f %% | %d |" % (k[1], " | ".join(share(key) for key in keys), 100 * none / n, n))
    kinds = Counter((c["r0"].get("coll_kind"), c["r1"].get("coll_kind")) for c in both)
    lines.append("")
    lines.append("Last collective kind (rank 0, rank 1): " + ", ".join("%s/%s %d" % (a, b, n)
                                                                         for (a, b), n in kinds.most_common()))
    splits = [("dispatches", lambda c: "%d / %d" % (c["r0"]["ops"], c["r1"]["ops"])),
              ("engram_rows id (rows hashed)", lambda c: c["r0"]["rows_id"]),
              ("collective in flight at GPU start (r0/r1)",
               lambda c: "%s / %s" % (c["r0"].get("coll_in_flight"), c["r1"].get("coll_in_flight")))]
    if mapped:
        splits += [("depth", lambda c: c.get("depth")), ("R", lambda c: c.get("R")),
                   ("accepted", lambda c: c.get("accepted")), ("context copy", lambda c: c.get("copy"))]
    if any(c["r0"].get("op_list") or c["r1"].get("op_list") for c in both):
        splits.append(("op list (rank 1)", lambda c: c["r1"].get("op_list")))
        splits.append(("waits (rank 1)", lambda c: c["r1"].get("waits")))
    for title, key in splits:
        groups = defaultdict(list)
        for c in both:
            groups[key(c)].append(c)
        lines += ["", "## By %s" % title, "",
                  "| %s | n | GPU span r0 | GPU span r1 | not overlapped r0 | r1 | Δ GPU end | gap to collective r0 | "
                  "r1 | gap to prior r0 | r1 | rank 0 gate-sum wait |" % title, "|---" * 12 + "|"]
        for value, cs in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:12]:
            cols = [q([c[k].get(key) for c in cs]) for key in ("span", "alone") for k in ("r0", "r1")]
            cols.append(q([c["d_ge"] for c in cs]))
            cols += [q([c[k].get(key) for c in cs]) for key in ("gap_coll", "gap_prior") for k in ("r0", "r1")]
            cols.append(q([c.get("wait0") for c in cs]))
            lines.append("| %s | %d | %s |" % (str(value).replace("|", "\\|"), len(cs), " | ".join(cols)))
    cost = [c for c in both if "cost" in c]
    if cost:
        ms = statistics.fmean([c["cycle_ms"] for c in both if c["cycle_ms"]] or [math.nan])
        mean = lambda key: statistics.fmean(c[key] for c in cost) / 1e6
        lines += ["", "## Critical path (estimate)", "",
                  "The gate sum is the first transport message rung after the verify's Engram rows end on rank 1 (the "
                  "same message on rank 0 in %d of %d cycles). Rank 0 waits there from its doorbell to the peer "
                  "message's receive reap; the lag it waits out is min(that wait, rank 1's doorbell lag), and the "
                  "part the gate explains is min(lag, Δ gate GPU end)." % (sum(1 for c in cost if c["sum_agree"]),
                                                                           len(cost)), "",
                  "| | value |", "|---|---|",
                  "| rank 0 wait at the gate sum, µs | %s |" % q([c["wait0"] for c in cost]),
                  "| rank 1 doorbell lag there, µs | %s |" % q([c["lag_bell"] for c in cost]),
                  "| lag waited out, mean per cycle | %.3f ms |" % mean("cost"),
                  "| of it explained by the gate, mean per cycle | %.3f ms |" % mean("cost_gate"),
                  "| cycle (decode span or verify spacing), mean | %.3f ms |" % ms,
                  "| gate share of the cycle (estimate) | %.2f %% |" % (100 * mean("cost_gate") / ms)]
    return "\n".join(lines) + "\n"


def run(dir0, dir1, log, track_ns, window):
    r0, r1 = load(dir0), load(dir1)
    if not r0.rows or not r1.rows:
        raise ValueError("no engram_rows rows: the capture predates them or holds no verify")
    offset, note = align(r0, r1, window)
    traces = dspark_traces(log if log is not None else Path(dir0) / "log")
    cycles, mapped, unmapped = analyse(r0, r1, traces, offset)
    return cycles, report(cycles, mapped, unmapped, note, r0, r1, track_ns)


def self_test():
    def ev(name, t0, t1=None, i=0, b=0, a=0, **kw):
        return dict(name=name, start_ns=t0, end_ns=t0 if t1 is None else t1, id=i, bytes=b, aux=a, **kw)
    OFF = 1_000_000_000  # rank 1's clock reads this much less
    ranks = [[], []]
    seq = 0
    for k in range(4):
        base = 100_000_000 + k * 30_000_000
        for rank, late in ((0, 0), (1, 400_000 if k % 2 else 0)):
            o = -OFF if rank else 0
            E = base + 3_000_000 + late
            rs = ranks[rank]
            cb = 10 * k + 1
            gather_end = base + 2_900_000 + late
            rs += [ev("serve_apply_decode", base + o, base + 25_000_000 + o, k),
                   ev("gpu_commit", base + 1_000_000 + o, None, cb - 1, 100, 30),
                   ev("gpu_command_buffer", base + 1_100_000 + o, base + 2_000_000 + o, cb - 1, 0, 4),
                   # Committed before the gate but still running at its end: not a buffer it can wait for.
                   ev("gpu_commit", base + 2_200_000 + o, None, cb + 5, 100, 20),
                   ev("gpu_command_buffer", base + 2_300_000 + o, E + 300_000 + o, cb + 5, 0, 4),
                   ev("jaccl_all_gather", base + 2_000_000 + o, gather_end + o, 7 * k + 1, 64, 2),
                   ev("gpu_commit", base + 2_500_000 + o, None, cb, 200, 12 if k % 2 else 17),
                   ev("gpu_command_buffer", base + 2_600_000 + o, E + 9_500 + o, cb, 0, 4),
                   ev("metal_kernel_schedule", base + 2_510_000 + o, base + 2_550_000 + o, cb, 0, 4),
                   ev("gpu_completed", E + 80_000 + o, None, cb, 0, 4),
                   ev("gpu_op", base + 2_400_000 + o, base + 2_400_100 + o, cb, 1, 1),
                   ev("gpu_op", base + 2_400_200 + o, base + 2_400_300 + o, cb, 0, 2),
                   ev("gpu_fence_wait", base + 2_400_400 + o, None, cb, 5 + k, 77),
                   # Waits on an earlier encoder of the gate itself (no release time) and on the prior buffer.
                   ev("gpu_encoder_wait", base + 2_400_500 + o, None, cb, cb, 0),
                   ev("gpu_encoder_wait", base + 2_400_600 + o, None, cb, cb - 1, 0),
                   ev("gpu_fence_update", base + 2_400_700 + o, None, cb, 3, 88),
                   ev("cpu_fence_wait", base + 2_450_000 + o, E - 1_000 + o, 88, 3),
                   # An older fence object at the same address reached the same value long before.
                   ev("cpu_fence_set", base - 5_000_000 + o, None, 77, 5 + k),
                   ev("cpu_fence_set", gather_end + 1_000 + o, None, 77, 5 + k),
                   # A rollback's re-hash, which the gate releases first; the block's hash, longer than the match
                   # tolerance; then the row reads.
                   ev("engram_hash", E + o, E + 9_000 + o, 2, 96, 8000),
                   ev("engram_hash_math", E + o, E + 8_000 + o, 2, 96, 7000),
                   ev("engram_hash", E + 10_000 + o, E + 210_000 + o, 2, 96, 8000),
                   ev("engram_hash_math", E + 10_000 + o, E + 12_000 + o, 2, 96, 1800),
                   ev("engram_hash_advice", E + 13_000 + o, E + 25_000 + o, 0, 48, 4000),
                   ev("engram_hash_pages", E + 13_000 + o, E + 25_000 + o, 52, 7, 6),
                   ev("engram_rows", E + 220_000 + o, E + 260_000 + o, 48),
                   ev("engram_rows_copy", E + 225_000 + o, E + 258_000 + o, 48, 1000, 3000),
                   ev("engram_rows", E + 261_000 + o, E + 300_000 + o, 48)]
            if k == 0:
                rs += [ev("gpu_op_name", 1, None, 1, op="Concatenate"), ev("gpu_op_name", 1, None, 2, op="Slice")]
        # The gate sum: rank 1 rings late in odd cycles, rank 0 waits it out.
        seq += 1
        bell0 = base + 3_320_000
        bell1 = base + 3_320_000 + (400_000 if k % 2 else 0)
        ranks[0] += [ev("tpc_doorbell", bell0, None, seq), ev("tpc_post", bell0, bell0 + 100, seq),
                     ev("tpc_recv_cqe", bell1 + 5_000, None, seq)]
        ranks[1] += [ev("tpc_doorbell", bell1 - OFF, None, seq), ev("tpc_post", bell1 - OFF, bell1 - OFF + 100, seq),
                     ev("tpc_recv_cqe", max(bell0, bell1) + 5_000 - OFF, None, seq)]
    def build(drop=()):
        out = []
        for rows in ranks:
            r = Rank()
            for e in rows:
                if e["name"] not in drop:
                    r.add(e)
            out.append(r.index())
        return out
    r0, r1 = build()
    offset, note = align(r0, r1)
    assert offset is not None and abs(offset(0) - OFF) <= 5_000, (offset(0), note)
    traces = [dict(depth=5, R=2, accepted=1, ms=25.0, copy=False)] * 4
    cycles, mapped, unmapped = analyse(r0, r1, traces, offset)
    assert len(cycles) == 4 and mapped and not unmapped and cycles[0]["depth"] == 5  # no prefill: no anchor
    for k, c in enumerate(cycles):
        g0, g1 = c["r0"], c["r1"]
        late = 400_000 if k % 2 else 0
        assert g0["cb"] == g1["cb"] == 10 * k + 1
        assert g0["E_minus_end"] == -9_500 and g0["op_list"] == "Concatenate,Slice"
        assert g0["gap_coll"] == 3_000_000 + 9_500 - 2_900_000
        assert g0["waits"] == "encoder_wait×1,encoder_wait(same buffer)×1,fence_wait×1", g0["waits"]
        assert g0["gap_fence_set"] == g0["gap_coll"] - 1_000 and abs(c["d_fence_set"] - late) <= 5_000
        assert g0["cpu_wait_return_minus_end"] == -10_500
        assert g0["cpu_release_to_set"] == g0["fence_set"] - (g0["E"] - 1_000)
        assert g0["gap_release"] == g0["gap_fence_set"]  # never the gate's own end
        assert g0["hash_profile"]["phase_wall"] == 2000 and g0["hash_profile"]["phase_cpu"] == 1800
        assert g0["hash_profile"]["advice"][0] == dict(wall=12_000, cpu=4000, calls=48, pages=52, samples=7, resident=6)
        assert g0["rows_profile"]["phase_wall"] == 33_000
        assert g0["gap_prior"] == g0["ge"] - (100_000_000 + k * 30_000_000 + 2_000_000)
        assert abs(c["d_ge"] - late) <= 5_000 and abs(c["d_coll_end"] - late) <= 5_000
        assert c["sum_agree"] and abs(c["cost"] - late) <= 5_000 and c["cost_gate"] <= c["cost"]
    text = report(cycles, mapped, unmapped, note, r0, r1, 150_000)
    assert "## By dispatches" in text and "12 / 12" in text and "17 / 17" in text
    assert "## By op list (rank 1)" in text and "Critical path" in text
    assert "Last Engram hash before the rows (rank 0: 4, rank 1: 4 matched)" in text and "24 / 28; 24 / 28" in text
    # With a prefill row the first decode is the request's anchor: left out, the other three map onto the traces.
    r0.prefill = [99_000_000]
    cycles, mapped, unmapped = analyse(r0, r1, traces[:3], offset)
    assert mapped and unmapped == 1 and len(cycles) == 3 and cycles[0]["R"] == 2
    # A bench capture has no serve rows: verifies are the groups of Engram rows, unmapped.
    b0, b1 = build(drop=("serve_apply_decode",))
    cycles, mapped, _ = analyse(b0, b1, traces, offset)
    assert len(cycles) == 4 and not mapped and cycles[1]["cycle_ms"] == 30.0
    assert abs(cycles[1]["d_ge"] - 400_000) <= 5_000 and "## By depth" not in report(cycles, mapped, 0, note, b0, b1,
                                                                                    150_000)
    # Without the opt-in rows the report degrades: no op list, no wait release.
    for r in (r0, r1):
        r.ops.clear()
        r.marks.clear()
    cycles, mapped, unmapped = analyse(r0, r1, traces[:3], offset)
    assert "op_list" not in cycles[0]["r0"] and "gap_release" not in cycles[0]["r0"]
    assert "op list" not in report(cycles, mapped, unmapped, note, r0, r1, 150_000)
    print("verify-gate-report self-test passed")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rank0", help="rank 0's run directory (native and serve timelines, log)")
    p.add_argument("--rank1", help="rank 1's run directory")
    p.add_argument("--log", help="rank log with dspark_request traces (default: RANK0/log)")
    p.add_argument("--out", help="write the Markdown report here (default: stdout)")
    p.add_argument("--cycles-out", help="write one JSON line per verify here")
    p.add_argument("--track-us", type=float, default=30.0, help="'follows' threshold for the GPU end (default 30)")
    p.add_argument("--window", type=int, default=1000, help="messages per clock-alignment window")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.rank0 or not args.rank1:
        p.error("--rank0 and --rank1 are required")
    cycles, text = run(args.rank0, args.rank1, args.log, args.track_us * US, args.window)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if args.cycles_out:
        with open(args.cycles_out, "w", encoding="utf-8") as f:
            for c in cycles:
                f.write(json.dumps(c, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        print("verify-gate-report: %s" % error, file=sys.stderr)
        sys.exit(1)
