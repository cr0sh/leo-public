#!/usr/bin/env python3
"""Tables of the prefill operator profile (docs/ops.md, "Prefill operator profile"): `leo-rank probe prefill-ops` runs
of one case, each with LEO_TIMELINE=1 LEO_TIMELINE_PASSES=1.

  tools/prefill-ops-report.py RUN_DIR [RUN_DIR ...] [--rank 0|1] [--json OUT.json]
  tools/prefill-ops-report.py --census RUN_DIR      # also, for each half and layer type: one row per dispatch, what each
                                                    # stage reads, writes and multiplies, and who reads its output

G, the productive GPU time: the union of the compute encoders of a pass without those that only spin on a fence. Spin:
what the spinning ones add to it. Idle: the rest of the pass. Contrasts are values of whole passes, taken per round
against the mean of R and R2, a block being a round and its mirror; launches are pooled as blocks, never as times.

The gates come first. A table under a failed gate is not evidence.
Tags as in tools/decode-ops-report.py: direct, probe, logical, inference.
"""
import argparse
import importlib.util
import json
import math
import statistics
import sys
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path


def tool(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ops = tool("decode-ops-report")
ROWS = {"gpu_compute_pass", "gpu_dispatch", "gpu_commit", "gpu_commit_reason"}
SPIN = "fence_wait"
GROUPS = {
    # hc_turn: a half's update of the streams, with the next half's input mix and projection; hc_norm then has its act_x
    "hyper-connection": ("hc_turn", "hc_mixes", "hc_norm", "hc_post"),
    "attention projections": ("wq_a_wkv", "wq_b", "wo_a", "wo_b"),
    # rope_attention is the tensor-unit kernel: rope_q, attention and rope_out of the other paths in one stage
    "attention core and unpack": ("unpack", "attention", "rope_attention"),
    "rope, norms, activations": ("norm_q", "norm_kv", "rope_q", "rope_out", "act_x"),
    "router and sorts": ("router", "routes", "route_sort", "tile_scan"),
    "experts' projections": ("gate_up", "down"),
    "shared expert": ("shared",),
    "SwiGLU and scatter": ("swiglu", "experts_out"),
    "index": ("index_query", "index_unpack", "index_scores", "index_select", "index_join", "index_keys"),
    "KV window, compressor, cache": ("window_kv", "compress", "cache_append"),
    "Engram": ("engram_read", "engram_rows", "engram_project", "engram_gate"),
    "rank crossing": ("crossing",),
}  # any other stage: "other"
TAKES_SUM = ("hc_turn", "hc_post")  # they add the rank sum of the chunk's half before them


# --- intervals --------------------------------------------------------------------------------------------------------

def union(spans):
    """The spans merged, in order."""
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def length(merged):
    return sum(b - a for a, b in merged)


# --- one pass ---------------------------------------------------------------------------------------------------------

class Encoder:
    """One compute encoder: its GPU span and what was dispatched into it."""

    def __init__(self, row):
        self.start, self.end = row["start_ns"], row["end_ns"]
        self.dispatches = []

    @property
    def spins(self):
        return all(d["kernel"] == SPIN for d in self.dispatches)


def stage_of(d):
    """(chunk, half, stage) of a dispatch; a hand-over to the CPU stream belongs to the half before it."""
    if d["stage"]:
        chunk, half, name = d["stage"].split("/")
        return int(chunk), int(half), name
    return None


class Pass:
    """The trace of one pass. `rows`: the native rows inside its window, by name."""

    def __init__(self, record, rows):
        self.arm, self.round, self.wall_ms, self.host_ms = record["arm"], record["round"], record["wall_ms"], record.get("host_ms")
        self.start, self.end = record["window_ns"]
        self.encoders = {}
        for r in rows["gpu_compute_pass"]:
            self.encoders[r["id"], r["bytes"]] = Encoder(r)
        self.commits = {r["id"]: r["aux"] for r in rows["gpu_commit"] if r["aux"]}
        self.reasons = {r["id"]: r["aux"] for r in rows["gpu_commit_reason"]}
        self.dispatches, self.missing = [], 0
        for r in rows["gpu_dispatch"]:
            d = dict(kernel=r["kernel_name"], stage=r["stage_name"], grid=tuple(r["grid"]), tg=tuple(r["tg"]), barrier=r["aux"],
                     repeat=r.get("repeat", 0), buffer=r["id"], encoder=r["bytes"])
            self.dispatches.append(d)
            enc = self.encoders.get((r["id"], r["bytes"]))
            if enc:
                enc.dispatches.append(d)
            else:
                self.missing += 1
        # Halves in the order they were built, and their dispatches.
        self.halves = {}
        for d in self.dispatches:
            s = stage_of(d)
            if s:
                self.halves.setdefault(s[:2], []).append(d)
        work = [(e.start, e.end) for e in self.encoders.values() if e.dispatches and not e.spins]
        every = [(e.start, e.end) for e in self.encoders.values()]
        self.work, self.every = union(work), union(every)

    def cuts_of(self, half):
        """How many dispatches MLX counted in each command buffer that holds work of the half, in order."""
        return [self.commits.get(b, 0) for b in dict.fromkeys(d["buffer"] for d in self.halves.get(half, []))]

    def split(self):
        """(G, spin, idle) in ms."""
        g, c = length(self.work), length(self.every)
        return g / 1e6, (c - g) / 1e6, (self.end - self.start - c) / 1e6

    def exposed(self):
        """{what ended it: [ms, gaps]} of the time without productive work, spin and idle: each gap by the first stage
        that ran after it. Those of TAKES_SUM waited for the rank sum of the half before it."""
        out = defaultdict(lambda: [0.0, 0])
        at = self.start
        for e in sorted((e for e in self.encoders.values() if e.dispatches and not e.spins), key=lambda e: e.start):
            if e.start > at:
                half, name = next((s[1:] for s in map(stage_of, e.dispatches) if s), (0, "unmarked"))
                name = ("attention's sum" if half % 2 else "MoE's sum") if name in TAKES_SUM else f"before {name}"
                gap = out["start of the pass" if at == self.start else name]
                gap[0] += (e.start - at) / 1e6
                gap[1] += 1
            at = max(at, e.end)
        out["end of the pass"] = [(self.end - at) / 1e6, 1]
        return out

    def side_by_side(self):
        """ms in which work of one chunk ran while another's did, once per further chunk."""
        by = defaultdict(list)
        for e in self.encoders.values():
            if e.dispatches and not e.spins:
                for chunk in {s[0] for s in map(stage_of, e.dispatches) if s}:
                    by[chunk].append((e.start, e.end))
        every = union(span for spans in by.values() for span in spans)
        return (sum(length(union(spans)) for spans in by.values()) - length(every)) / 1e6

    def stage_ms(self):
        """Of the working encoders, each named by its stage (or "several"), {(chunk, half, stage): [shared, exclusive,
        envelope] ms} and {stage: {other: ms both ran}}. Shared: every instant divided among the encoders running then, so
        that all stages add up to G. Exclusive: what no other stage ran beside."""
        ends = []
        for i, e in enumerate(self.encoders.values()):
            if e.dispatches and not e.spins:
                stages = {stage_of(d) or (None, None, "unmarked") for d in e.dispatches}
                name = stages.pop() if len(stages) == 1 else (None, None, "several")
                ends += [(e.start, 1, i, name), (e.end, 0, i, name)]
        ms, beside = defaultdict(lambda: [0.0, 0.0, 0.0]), defaultdict(Counter)
        running, at = {}, 0
        for t, starts, i, name in sorted(ends, key=lambda x: x[:3]):
            span, now = (t - at) / 1e6, set(running.values())
            if span:
                for s in running.values():
                    ms[s][0] += span / len(running)
                    ms[s][2] += span
                for s in now:
                    if len(now) == 1:
                        ms[s][1] += span
                    for other in now - {s}:
                        beside[s][other] += span
            at = t
            if starts:
                running[i] = name
            else:
                del running[i]
        return ms, beside


# --- one launch -------------------------------------------------------------------------------------------------------

def layer_type(l):
    if l["ratio"] == 0:
        kind = "window only"
    else:
        kind = f"ratio {l['ratio']}"
        if l["candidate_source"]:
            kind += ", KV, index and candidate source"
        elif l["kv_source"]:
            kind += ", KV and index source"
        elif l["index_source"]:
            kind += ", index on candidates"
    return kind + (", Engram" if l["engram"] else "")


class Launch:
    def __init__(self, path, rank):
        self.path, self.rank = str(path), rank
        rows = ops.jsonl(Path(path) / f"rank{rank}" / "probe-prefill-ops.jsonl")
        by = defaultdict(list)
        for r in rows:
            by[r["kind"]].append(r)
        if len(by["case"]) != 1 or len(by["end"]) != 1:
            raise ValueError(f"{path}: expected one case and one end record: incomplete, or several launches")
        self.case, self.records, self.end = by["case"][0], by["pass"], by["end"][0]
        self.types = [layer_type(l) for l in self.case["layers"]]
        self.stages = by["stages"]
        self.error, native = None, []
        try:
            native = ops.native(path, rank, ROWS)
        except ValueError as e:
            self.error = str(e)
        names = self.names(path, rank)
        self.events = 0
        with open(Path(path) / f"rank{rank}" / "native-timeline.jsonl", encoding="utf-8") as f:
            self.events = sum(1 for _ in f)
        starts = [r["start_ns"] for r in native]
        self.passes = []
        for rec in self.records:
            mine = defaultdict(list)
            if rec["arm"] != "N" and not self.error:
                for r in native[bisect_left(starts, rec["window_ns"][0]):bisect_left(starts, rec["window_ns"][1])]:
                    if r["name"] == "gpu_dispatch":
                        r = dict(r, kernel_name=names.get(r["kernel"], "?"), stage_name=names.get(r.get("stage"), ""))
                    mine[r["name"]].append(r)
            self.passes.append(Pass(rec, mine))

    @staticmethod
    def names(path, rank):
        out = {}
        with open(Path(path) / f"rank{rank}" / "native-timeline.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.startswith('{"name":"gpu_op_name"'):
                    r = json.loads(line)
                    out[r["id"]] = r["op"]
        return out

    def of(self, arm):
        return {p.round: p for p in self.passes if p.arm == arm}


def signature(dispatches):
    return [(d["stage"], d["kernel"], d["grid"], d["tg"]) for d in dispatches if not d["repeat"]]


# --- the report -------------------------------------------------------------------------------------------------------

class Report:
    def __init__(self, paths, rank):
        self.launches = [Launch(p, rank) for p in paths]
        first = self.launches[0].case
        for l in self.launches[1:]:
            for key in ("case", "cached", "rows", "tokens_sha256", "arms", "layers"):
                if l.case[key] != first[key]:
                    raise ValueError(f"{l.path}: another {key} than {self.launches[0].path}")
        self.rank, self.case, self.types = rank, first, self.launches[0].types
        self.arms = list(first["arms"])
        self.gates, self.tables = [], []
        self.repeats = {arm: what["repeat"] for arm, what in first["arms"].items() if what and what["repeat"]}
        self.build()

    def contrast(self, value, arm, base=("R", "R2")):
        """{block: mean over its two rounds of value(arm's pass) - mean value of the base arms}, blocks by launch."""
        out = {}
        for i, l in enumerate(self.launches):
            mine, refs = l.of(arm), [l.of(b) for b in base if b in self.arms]
            for r in sorted(mine):
                if r % 2 or r + 1 not in mine:
                    continue
                diffs = [value(mine[q]) - statistics.fmean(value(x[q]) for x in refs) for q in (r, r + 1)]
                out[i, r // 2] = statistics.fmean(diffs)
        return out

    def mean(self, value, arm):
        return statistics.fmean(value(p) for l in self.launches for p in l.of(arm).values())

    def gate(self, name, ok, detail):
        self.gates.append(dict(gate=name, result="PASS" if ok else "FAIL" if ok is not None else "open", detail=detail, tag="direct"))

    def within(self, name, e, limit, detail):
        """Passes when the whole interval lies inside ±limit; open with too few blocks for an interval."""
        self.gate(name, None if math.isinf(e["half"]) else abs(e["mean"]) + e["half"] <= limit, detail)

    def build(self):
        self.g = lambda p: p.split()[0]
        errors = [l.error for l in self.launches if l.error]
        missing = sum(p.missing for l in self.launches for p in l.passes)
        events = max(l.events for l in self.launches)
        self.gate("trace complete", not errors and not missing, "; ".join(errors) or f"{events} rows in the largest file, {missing} dispatches without a sampled encoder")
        records = [(l, r) for l in self.launches for r in l.records]
        bad = Counter(r["arm"] for _, r in records if False in (r["residuals"], r["taps"], r["cache"]))
        self.gate("bytes of every pass", not bad, ", ".join(f"{a} ({n})" for a, n in bad.items()) or f"{len(records)} passes compared")
        if errors:
            return
        self.census_gate()
        self.noise_gates()
        self.known_gate()
        # Of every pass of S: its stages' times and what they ran beside.
        self.split = [p.stage_ms() for l in self.launches for p in l.of("S").values()]
        self.passes_table()
        self.exposed_table()
        if self.split:
            self.summary_tables()
            self.stage_table()
        self.treated_table()

    def census_gate(self):
        """Each half's dispatches as in R. Barriers and commits also depend on which rank sums had
        arrived when MLX encoded their consumers, so they vary within R too: patterns that no pass of R showed are listed."""
        differ, new, varies, halves = Counter(), Counter(), set(), 0
        for l in self.launches:
            refs = [p for p in l.passes if p.arm in ("R", "R2")]
            halves = len(refs[0].halves)
            pattern = lambda q, half: (tuple(d["barrier"] for d in q.halves.get(half, []) if not d["repeat"]), tuple(q.cuts_of(half)))
            known = {half: {pattern(q, half) for q in refs} for half in refs[0].halves}
            varies |= {half for half, patterns in known.items() if len(patterns) > 1}
            for p in l.passes:
                if p.arm == "N":
                    continue
                for half in refs[0].halves:
                    if signature(p.halves.get(half, [])) != signature(refs[0].halves[half]):
                        differ[p.arm, half] += 1
                    elif not self.case["arms"][p.arm]["split"] and pattern(p, half) not in known[half]:
                        new[p.arm, half] += 1
        name = lambda h: f"chunk {h[0]} layer {h[1] // 2} {'MoE' if h[1] % 2 else 'attention'}"
        listed = lambda c: ", ".join(f"{a} at {name(h)} ({n})" for (a, h), n in c.most_common(8))
        self.gate("every half's dispatches as in R", not differ, listed(differ) or f"identical in {halves} halves")
        self.gates.append(dict(gate="barriers and commits as in R", result="listed", tag="direct", detail=
            f"vary within R in {len(varies)} of {halves} halves" + (": " + ", ".join(map(name, sorted(varies)[:8])) if varies else "") +
            "; patterns R never showed: " + (listed(new) or "none")))
        for key, gate, arms in (("skipped", "every dispatch of the known cost was repeated", ("X1", "X2")), ("unmarked", "every dispatch has a stage", self.arms)):
            missed = defaultdict(set)
            for r in (r for l in self.launches for r in l.records if r["arm"] in arms):
                for k, n in r.get(key, {}).items():
                    missed[f"{k.split('/', 2)[-1]} ({n})"].add(r["arm"])
            self.gate(gate, not missed, "; ".join(f"{k} in {', '.join(a for a in arms if a in at)}" for k, at in sorted(missed.items())) or "none missed")

    def noise_gates(self):
        ref = self.mean(self.g, "R")
        if "R2" in self.arms:
            found = ops.intervals({"g": self.contrast(self.g, "R2", ("R",))})["g"]
            wall = ops.intervals({"wall": self.contrast(lambda p: p.wall_ms, "R2", ("R",))})["wall"]
            limit = 0.003 * ref
            self.within("R2 - R within 0.3 % of G", found, limit, f"G {ops.est(found, 2)} ms, limit ±{limit:.2f} ms; wall {ops.est(wall, 2)} ms")
        if "N" in self.arms:
            wall = ops.intervals({"N": self.contrast(lambda p: p.wall_ms, "N")})["N"]
            limit = 0.005 * self.mean(lambda p: p.wall_ms, "N")
            self.within("tracing and marks cost under 0.5 % of the pass", wall, limit, f"wall N - R {ops.est(wall, 2)} ms, limit ±{limit:.2f} ms")
        if "S" in self.arms:
            split = ops.intervals({"S": self.contrast(self.g, "S")})["S"]
            limit = 0.02 * ref
            self.within("an encoder per stage costs under 2 % of G", split, limit, f"G S - R {ops.est(split, 2)} ms, limit ±{limit:.2f} ms")

    def known_gate(self):
        if not {"X1", "X2"} <= set(self.arms):
            return
        one, two = self.contrast(self.g, "X1"), self.contrast(self.g, "X2")
        found = ops.intervals({"X1": one, "X2": two, "gap": {u: two[u] - 2 * one[u] for u in one if u in two}})
        limit, gap = 0.05 * abs(found["X2"]["mean"]), found["gap"]
        zero = "too few blocks" if math.isinf(gap["half"]) else "inconsistent with additive" if gap["resolved"] else "consistent with additive"
        self.within(f"known cost ({self.case['known']}): X2 - R is twice X1 - R within 5 %", gap, limit,
                    f"X1 {ops.est(found['X1'], 2)} ms, X2 {ops.est(found['X2'], 2)} ms, X2 - 2 X1 {ops.est(gap, 2)} ms ({zero}), limit ±{limit:.2f} ms")

    def passes_table(self):
        rows = []
        for arm in self.arms:
            traced = arm != "N"
            part = lambda i: self.mean(lambda p: p.split()[i], arm) if traced else None
            other = arm not in ("R", "R2")
            d = ops.intervals({arm: self.contrast(self.g, arm)})[arm] if traced and other else None
            w = ops.intervals({arm: self.contrast(lambda p: p.wall_ms, arm)})[arm] if other else None
            rows.append(dict(arm=arm, g=part(0), spin=part(1), idle=part(2), wall=self.mean(lambda p: p.wall_ms, arm), both=self.mean(Pass.side_by_side, arm) if traced else None,
                             host=self.mean(lambda p: p.host_ms, arm), diff=d, wall_diff=w, tag="probe" if other else "direct"))
        self.tables.append(ops.table("Passes, ms", [("arm", "Arm", str), ("g", "G", ops.num), ("spin", "Spin", ops.num), ("idle", "Idle", ops.num),
                                                    ("wall", "Wall", ops.num), ("both", "Chunks side by side", ops.num), ("host", "Host CPU", ops.num), ("diff", "G - R", ops.est), ("wall_diff", "Wall - R", ops.est)], rows,
                                     "Each interval is of its own row. Chunks side by side: encoders of two chunks ran at once."))

    def exposed_table(self):
        """The waits of the arms that do production's work, by what ended them."""
        arms = [a for a in self.arms if a == "R" or a in ("S", "F")]
        waits = {id(p): p.exposed() for l in self.launches for p in l.passes if p.arm in (*arms, "R2")}
        mean = lambda name, a, i=0: self.mean(lambda p: waits[id(p)].get(name, (0.0, 0))[i], a)
        names = sorted({name for w in waits.values() for name in w})
        shown = {name: [name] for name in names if max(mean(name, a) for a in arms) >= 0.5}
        shown["other"] = [name for name in names if name not in shown]
        value = lambda row, i=0: lambda p: sum(waits[id(p)].get(name, (0.0, 0))[i] for name in shown[row])
        found = {(a, n): ops.intervals({n: self.contrast(value(n), a)})[n] for a in arms if a != "R" for n in shown}
        rows = [dict(arm=a, what=n, ms=self.mean(value(n), a), gaps=self.mean(value(n, 1), a), diff=found.get((a, n)), tag="probe" if a != "R" else "direct") for a in arms for n in shown]
        rows.sort(key=lambda row: (arms.index(row["arm"]), row["what"] == "other", -row["ms"]))
        self.tables.append(ops.table("Exposed waits, ms a pass", [("arm", "Arm", str), ("what", "Waited for", str), ("ms", "ms", ops.num), ("gaps", "Gaps", ops.num), ("diff", "Against R", ops.est)], rows,
                                     "Spin and idle: no productive encoder of any chunk ran. Named by the first stage to run afterwards: hc_turn and hc_post add the rank sum of the half before it. Other: under 0.5 ms in every arm. Each interval is of its own row."))

    def summary_tables(self):
        """Shared time of a pass in groups of stages and by stage, over all chunks and layers."""
        shared, kinds = defaultdict(float), defaultdict(lambda: defaultdict(list))
        for stages, _ in self.split:
            for (_, half, name), ms in stages.items():
                shared[name] += ms[0] / len(self.split)
                layer = self.case["layers"][half // 2] if half is not None else None
                kinds[name]["none" if not layer else "sources" if layer["index_source"] else layer["ratio"]].append(ms[0])
        total = sum(shared.values())
        group = {name: g for g, names in GROUPS.items() for name in names}
        rows = [dict(stage=name, group=group.get(name, "other"), shared=ms, share=100 * ms / total, count=round(sum(map(len, kinds[name].values())) / len(self.split)),
                     tag="probe", **{str(k): statistics.fmean(v) for k, v in kinds[name].items()}) for name, ms in shared.items()]
        rows.sort(key=lambda row: -row["shared"])
        groups = [dict(group=g, shared=sum(row["shared"] for row in rows if row["group"] == g), stages=", ".join(row["stage"] for row in rows if row["group"] == g), tag="probe")
                  for g in dict.fromkeys(row["group"] for row in rows)]
        for g in groups:
            g["share"] = 100 * g["shared"] / total
        groups.sort(key=lambda g: -g["shared"])
        note = f"Mean of {len(self.split)} passes of S, all chunks and layers; the rows add up to {total:.1f} ms. An instant with several stages running is divided among them by count: an inference."
        self.tables.append(ops.table("Groups of stages: shared ms a pass (diagnostic)", [("group", "Group", str), ("shared", "Shared, ms", ops.num), ("share", "% of G", ops.num), ("stages", "Stages", str)], groups, note))
        ms = lambda x: ops.num(x, 3)
        self.tables.append(ops.table("Stages: shared ms a pass (diagnostic)", [
            ("stage", "Stage", str), ("group", "Group", str), ("shared", "Shared, ms", ops.num), ("share", "% of G", ops.num), ("count", "Times a pass", str),
            ("0", "Each, ratio 0", ms), ("1", "Each, ratio 1", ms), ("2", "Each, ratio 2", ms), ("sources", "Each, index sources", ms)], rows,
            "Times: how many half-layers of how many chunks have the stage. Each: mean ms of one time, by the layer's compress ratio; index sources apart from their ratio."))

    def stage_table(self):
        """The split arm: ms of a stage per chunk and layer, by layer type and the chunk's rows."""
        found, total, envelopes = defaultdict(list), 0.0, 0.0
        partners = defaultdict(Counter)
        for stages, beside in self.split:
            key = lambda s: ("—", s[2], None, "—") if s[1] is None else ("MoE" if s[1] % 2 else "attention", s[2], s[0], self.types[s[1] // 2])
            for s, ms in stages.items():
                total += ms[0]
                envelopes += ms[2]
                found[key(s)].append((s[1] and s[1] // 2, ms))
                for other, both in beside[s].items():
                    partners[key(s)][other[2] + ("" if other[0] == s[0] else " (other chunk)")] += both
        rows = []
        for (half, name, chunk, kind), values in found.items():
            layers = defaultdict(list)
            for layer, ms in values:
                layers[layer].append(ms)
            per = [[statistics.fmean(x) for x in zip(*v)] for v in layers.values()]
            shared, alone, envelope = (statistics.fmean(x) for x in zip(*per))
            top = ", ".join(f"{other} {both / len(values):.2f}" for other, both in sorted(partners[half, name, chunk, kind].items(), key=lambda x: (-x[1], x[0]))[:3])
            rows.append(dict(half=half, stage=name, chunk="—" if chunk is None else str(chunk), rows=self.chunk_rows(chunk), type=kind, layers=len(per),
                             shared=shared, lo=min(x[0] for x in per), hi=max(x[0] for x in per), alone=alone, envelope=envelope, beside=top or None,
                             share=100 * sum(ms[0] for _, ms in values) / total, tag="probe"))
        rows.sort(key=lambda r: (r["half"] == "MoE", r["chunk"], r["type"], -r["shared"]))
        ms = lambda x: ops.num(x, 3)
        self.tables.append(ops.table("Stages, one encoder each: ms per chunk and layer (diagnostic)", [
            ("half", "Half", str), ("chunk", "Chunk", str), ("rows", "Rows", str), ("type", "Layer type", str), ("stage", "Stage", str), ("layers", "Layers", str),
            ("shared", "Shared", ms), ("lo", "Least", ms), ("hi", "Most", ms), ("share", "% of G", ops.num), ("alone", "Exclusive", ms), ("envelope", "Envelope", ms),
            ("beside", "Ran beside (ms)", str)], rows,
            f"Shared: every instant divided among the encoders running then; the stages add up to {total / len(self.split):.1f} ms per pass, G is {self.mean(self.g, 'S'):.1f}. "
            f"Exclusive: no other stage ran. Envelope: start to end, {envelopes / len(self.split):.1f} ms per pass. Shared time divides by count, not by use: an inference."))

    def chunk_rows(self, chunk):
        return "—" if chunk is None else str(self.case["chunks"][chunk][1])

    def treated_table(self):
        """What each repeated stage adds to a pass, beside its shared time in S."""
        if not self.repeats:
            return
        labels = {s for half in next(iter(self.launches[0].of("R").values())).halves.values() for s in map(stage_of, half)}
        found = ops.intervals({(what, arm): self.contrast(value, arm) for arm in self.repeats for what, value in (("g", self.g), ("wall", lambda p: p.wall_ms))})
        rows = []
        for arm, (stage, n) in self.repeats.items():
            on = [s for s in labels if s[2] == stage]
            record = next(r for r in self.launches[0].records if r["arm"] == arm)
            again, skipped = record["repeated"] // n, sum(record["skipped"].values())
            g = found["g", arm]
            rows.append(dict(arm=arm, stage=stage, count=n * len(on), issued=f"{again} of {again + skipped}", g=g, each=ops.scaled(g, 1 / (n * len(on))),
                             shared=statistics.fmean(sum(n * ms[s][0] for s in on) for ms, _ in self.split) if self.split else None, wall=found["wall", arm], tag="probe"))
        rows.sort(key=lambda row: -row["g"]["mean"])
        single = [row for row in rows if row["arm"][0] == "+"]
        total = sum(row["g"]["mean"] for row in single)
        self.tables.append(ops.table("Stages one at a time, ms", [
            ("arm", "Arm", str), ("stage", "Stage", str), ("count", "Times a pass", str), ("issued", "Dispatches", str), ("g", "G, ms a pass", ops.est), ("each", "G, ms each", lambda e: ops.est(e, 4)),
            ("shared", "Shared time in S", ops.num), ("wall", "Wall, ms a pass", ops.est)], rows,
            "What the stage adds when it is issued once more (X2: twice). The intervals hold together. "
            "Dispatches: those issued again, of all in the stage; where some are missing the arm costs less than the stage. "
            "Shared time as in the stage table, for as many times."
            + (f" The {len(single)} arms of --each add {total:.1f} ms together; G of R is {self.mean(self.g, 'R'):.1f} ms: an inference." if single else "")))

    def described(self):
        """What the graph says of every stage, for the first layer of each type, and the arrays passed between stages."""
        p = next(iter(self.launches[0].of("R").values()))
        nax = {}
        for d in p.dispatches:
            s = stage_of(d)
            if s:
                nax[s] = nax.get(s, False) or "nax" in d["kernel"].lower()
        stages, passed = [], []
        for record in self.launches[0].stages:
            chunk, half = record["chunk"], record["half"]
            where = dict(half="MoE" if half % 2 else "attention", chunk=str(chunk), rows=self.chunk_rows(chunk), type=self.types[half // 2])
            readers = defaultdict(list)
            for s in record["stages"]:
                size = Counter()
                for r in s["reads"]:
                    size[r["class"]] += r["bytes"]
                    if r["class"] == "intermediate" and s["stage"] not in readers[r["from"].split("/")[2]]:
                        readers[r["from"].split("/")[2]].append(s["stage"])
                touched, of = s["experts"] or (None, None)
                stages.append(dict(where, stage=s["stage"], weights=size["weights"] / 1e6, residual=(size["residual"] + size["mixes"] + size["rank sum"]) / 1e6,
                                   kv=(size["kv"] + size["index"]) / 1e6, between=size["intermediate"] / 1e6, other=size["other"] / 1e6,
                                   writes=sum(w["bytes"] for w in s["writes"]) / 1e6, macs=s["macs"] / 1e9,
                                   unit="—" if not s["macs"] else "tensor" if nax.get((chunk, half, s["stage"])) else "SIMD",
                                   experts=f"{touched} of {of}" if of else None, tag="logical"))
            for s in record["stages"]:
                if readers.get(s["stage"]):
                    passed.append(dict(where, stage=s["stage"], readers=", ".join(readers[s["stage"]]), mb=sum(w["bytes"] for w in s["writes"]) / 1e6, tag="logical"))
        at = [("half", "Half", str), ("chunk", "Chunk", str), ("rows", "Rows", str), ("type", "Layer type", str), ("stage", "Stage", str)]
        mb = lambda key, head: (key, head, lambda x: ops.num(x, 1))
        return [
            ops.table("Stages by the graph: MB read and written, 10⁹ multiply-adds", at + [
                mb("weights", "Weights"), mb("residual", "Residual, mixes, sums"), mb("kv", "KV and index"), mb("between", "Intermediates"), mb("other", "Other"), mb("writes", "Written"),
                ("macs", "Multiply-adds", ops.num), ("unit", "Unit", str), ("experts", "Experts touched", str)], stages,
                "Whole arrays, each once, however the stage reads them: not traffic. Of the experts' weights only those touched are read. Unit: tensor when a kernel of the stage is one."),
            ops.table("Intermediates: arrays that only pass from one stage of a half to others", at + [("readers", "Read by", str), mb("mb", "MB written")], passed)]

    def census(self):
        """One row per dispatch of production, for each half of the first layer of every type, chunk by chunk."""
        p = next(iter(self.launches[0].of("R").values()))
        same = defaultdict(set)
        for (chunk, half), ds in p.halves.items():
            same[chunk, half % 2, self.types[half // 2]].add(tuple((s[0].split("/")[2], *s[1:]) for s in signature(ds) if s[0]))
        rows, seen = [], set()
        for (chunk, half), ds in p.halves.items():
            key = (chunk, half % 2, self.types[half // 2])
            if key in seen:
                continue
            seen.add(key)
            last = None
            for i, d in enumerate(ds, 1):
                before = "barrier" if d["barrier"] else "none"
                if last is None or (d["buffer"], d["encoder"]) != (last["buffer"], last["encoder"]):
                    before = "new encoder" if last and last["buffer"] == d["buffer"] else "new buffer"
                follows = ds[i] if i < len(ds) else None
                commit = ""
                if not follows or follows["buffer"] != d["buffer"]:
                    why = p.reasons.get(d["buffer"], 0)
                    commit = {0: "end of eval", 1: "dispatch count", 2: "size", 3: "count and size"}[why]
                rows.append(dict(half="attention" if half % 2 == 0 else "MoE", chunk=str(chunk), rows=self.chunk_rows(chunk), type=key[2], layer=half // 2, n=i,
                                 stage=(stage_of(d) or (0, 0, "unmarked"))[2], kernel=d["kernel"], grid="×".join(map(str, d["grid"])), tg="×".join(map(str, d["tg"])),
                                 before=before, commit=commit or None, alike="yes" if len(same[key]) == 1 else "no", tag="direct"))
                last = d
        cols = [("half", "Half", str), ("chunk", "Chunk", str), ("rows", "Rows", str), ("type", "Layer type", str), ("layer", "Layer", str), ("n", "#", str), ("stage", "Stage", str), ("kernel", "Kernel", str),
                ("grid", "Threads", str), ("tg", "Threadgroup", str), ("before", "Before it", str), ("commit", "Commit after", str), ("alike", "All layers of the type alike", str)]
        unmarked = Counter(d["kernel"] for d in p.dispatches if not d["stage"])
        return ops.table("Dispatches in encode order", cols, rows, "Dispatches without a stage: " + (", ".join(f"{k} ({n})" for k, n in unmarked.most_common()) or "none") + ".")

    def result(self, census=False):
        c = self.case
        notes = [f"Case `{c['case']}`, rank {self.rank}: {c['rows']} rows after {c['cached']} cached; {len(self.launches)} launches, "
                 f"{sum(l.end['pairs'] for l in self.launches)} blocks of two mirrored rounds."]
        failed = [g["gate"] for g in self.gates if g["result"] == "FAIL"]
        if failed:
            notes.append(f"**{len(failed)} gates failed: nothing below is evidence until they are explained.**")
        gates = ops.table("Gates", [("gate", "Gate", str), ("result", "Result", str), ("detail", "Detail", str)], self.gates)
        extra = [*self.described(), self.census()] if census and not any(l.error for l in self.launches) else []
        return dict(title="Prefill operators", notes=notes, tables=[gates] + self.tables + extra)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", metavar="RUN_DIR")
    p.add_argument("--rank", type=int, choices=(0, 1), help="one rank only (default: both)")
    p.add_argument("--census", action="store_true")
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    reports = [Report(a.runs, r).result(a.census) for r in ([a.rank] if a.rank is not None else [0, 1])]
    if a.json:
        a.json.write_text(json.dumps(ops.plain(reports)))
    for r in reports:
        print(ops.markdown(r))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as e:
        sys.exit(f"error: {e}")
