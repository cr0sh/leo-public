#!/usr/bin/env python3
"""Where a batched DSpark cycle's time goes, by its verify rows N, or a batched plain step's, from one traced run (docs/ops.md,
"Decode operator profile").

  tools/batch-cycle-report.py RUN_DIR [--client CLIENT.jsonl] [--also RUN_DIR:CLIENT.jsonl]... [--bands LO-HI,...] [--most N] [--json]

RUN_DIR is a served run with LEO_TIMELINE=1 (better also LEO_TIMELINE_PASSES=1); the client file of batch-decode-profile.py
tells its sets apart. Only the steady cycles count: as many streams as the run ever had in a call, none joining, no prefill
since the last cycle.

A cycle's period runs from the start of one `serve_spec_batch` to the next. Every instant goes to exactly one bucket, by the
rules of decode-cycle-report.py, so the buckets add up to the period; what ran beside is listed apart and never added.
The evaluations of a cycle are told apart by their order: the ids and the Engram inputs; one per layer (the ones with TP
sums); the head with its gather and the sampling submitted with it; the index keys; the draft (the next one with TP sums).
Builds before 2026-12-24 submitted only the first stream's sampling with the head and every other stream's apart: such an
evaluation is known by its sampler kernels.
--also adds the steady cycles of another run; --bands takes these classes of N, which may overlap, instead of the usual ones.

The wait for layer 1's Engram rows has a table of its own, over all steady cycles: a cycle counts as one without a wait only when its trace shows
that the rows were there in time. A cycle whose trace does not tell is left out and counted. It needs LEO_TIMELINE_PASSES=1.

A run with `--decode plain` is known by its ticks and gets the tables of its plain steps, per set of the client. A step is queued while the
GPU runs the one before, so its period runs on the GPU, from the end of one step's pick to the end of the next one's. These tables need
LEO_TIMELINE_PASSES=1: a pass is split into work and spins, and what lies between two passes is idle.
"""
import argparse
import importlib.util
import json
import re
import statistics
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path


def tool(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


single, batch = tool("decode-cycle-report"), tool("batch-decode-profile")
ops, timeline = single.ops, single.timeline
single.CHAIN = {"carried": "GPU: draft carried in from the previous cycle", "inputs": "GPU: ids and Engram hash inputs",
                "verify": "GPU: verify layers", "head": "GPU: head, gather and the sampling submitted with it",
                "sampling": "GPU: sampling submitted apart", "draft": "GPU: this cycle's draft, after its packets"}

LAYERS = 40
BANDS = [(2, 7), *(b[1:] for b in batch.BANDS)]  # 2–7: with fewer than eight streams
NAMES = single.NATIVE | {"gpu_op", "gpu_event_wait", "cpu_event_signal", "engram_hash_math", "engram_hash_advice", "engram_rows_copy", "engram_rows_advice",
                         "engram_rows_pages"}
ENGRAM = (1, 14)  # the Engram layers, in the order their rows are read
TYPE = {n: name for name, layers in ops.LAYERS for n in layers}
PARTS = {"inputs": "ids and Engram hash inputs", "head": "head and sampling with it", "sampling": "sampling apart",
         "other": "index keys and rest", "draft": "draft", "gathered": "head and gather", "pick": "pick", "keys": "index keys"}
LEO = {"CustomKernel", "WindowKernel", "TpAllSum"}  # primitives that run a kernel of our own
COPY = re.compile(r"^(?:g{1,2}(?:n(?P<per>\d+)|\d)|(?P<wide>v2|vn|s2|sn)|v|s)(?:large)?(?:_dynamic)?_copy(?P<types>\w+)$")
SIZES = {"bool_": 1, "uint8": 1, "int8": 1, "uint16": 2, "int16": 2, "float16": 2, "bfloat16": 2, "uint32": 4, "int32": 4, "float32": 4,
         "uint64": 8, "int64": 8, "complex64": 8}
LARGE = 256 << 10  # bytes; an append writes far less
STAMP = 20_000  # ns: the CPU stamps a release just after it, so the pass that waited may begin that much earlier


# --- input ------------------------------------------------------------------------------------------------------------

def native(run, rank, lo, hi, first_use=None):
    """The rank's native rows that start in [lo, hi], by time; a whole trace of eight streams does not fit in memory.
    first_use: filled with {kernel: when the process first dispatched it}."""
    source, out, lines, first = timeline.FILES[0], [], [], {}

    def parse():  # as one array: far faster than line by line, and equal keys are shared
        out.extend(json.loads("[" + ",".join(lines) + "]"))
        lines.clear()

    with open(Path(run) / f"rank{rank}" / source, encoding="utf-8") as f:
        for line in f:
            if not line.startswith('{"name"'):
                continue
            _, _, _, name, rest = line.split('"', 4)
            if name in NAMES:
                start = int(rest.split(":", 1)[1].split(",", 1)[0])
                if name == "gpu_dispatch" and first_use is not None:
                    kernel = int(rest.split('"kernel":', 1)[1].split(",", 1)[0])
                    first[kernel] = min(start, first.get(kernel, start))
                if not lo <= start <= hi:
                    continue
            elif name != "gpu_op_name" and not name.startswith("timeline_"):
                continue
            lines.append(line)
            if len(lines) == 20_000:
                parse()
    parse()
    for e in out:
        e["source"] = source
    timeline.validate_native(out, rank)
    timeline.name_ops(out)
    if first_use is not None:
        names = {e["id"]: e["op"] for e in out if e["name"] == "gpu_op_name"}
        first_use.update({names.get(k, f"kernel {k}"): at for k, at in first.items()})
    # An op's row is written after those of its dispatches, but starts no later than they do.
    return sorted((e for e in out if e["name"] in NAMES), key=lambda e: (e["start_ns"], e["name"] != "gpu_op"))


def steady_calls(run, sets):
    """The steady calls in order: tick, N, draft rows, set, and whether the next one follows on."""
    serve = sorted(ops.jsonl(Path(run) / "rank0" / "serve-timeline.jsonl"), key=lambda e: e["start_ns"])
    logs = [{r["id"]: r["trace"] for r in batch.profile.requests(Path(run) / f"rank{r}" / "log")[0]} for r in (0, 1)]
    untimed = [{i: [x[:batch.MS] + x[batch.MS + 1:] for x in t] for i, t in log.items()} for log in logs]
    if untimed[0] != untimed[1]:
        raise ValueError(f"{run}: the ranks ran different cycles")
    got, seen = defaultdict(set), Counter()
    for e in serve:
        if e["name"] == "serve_event_send":
            got[e["id"]].add(e["request_id"])
    ticks = [e for e in serve if e["name"] in ("serve_spec_batch", "serve_spec_cycle")]
    turns = Counter(r for e in ticks for r in got[e["id"]])
    calls = []
    for e in ticks:
        recs = {}
        for r in got[e["id"]]:
            # A request that starts alone emits its activation's tokens in a tick of its own, which has no record.
            i = seen[r] - (turns[r] - len(logs[0].get(r, ())))
            seen[r] += 1
            if i >= 0:
                recs[r] = (i, logs[0][r][i])
        if any(turns[r] - len(logs[0].get(r, ())) not in (0, 1) for r in recs):
            raise ValueError(f"{run}: tick {e['id']}: a request's ticks are not its records")
        if len(recs) < 2:
            calls.append(None)
            continue
        shared = {batch.signature(x) for _, x in recs.values()}
        rows, streams, drafts, tokens = shared.pop()
        if shared or len(recs) != streams or sum(x[batch.ROWS] for _, x in recs.values()) != rows or tokens != e["aux"]:
            raise ValueError(f"{run}: tick {e['id']}: its records do not add up")
        calls.append(dict(tick=e["id"], start=e["start_ns"], n=rows, drafts=drafts, streams=streams, tokens=tokens,
                          joining=any(i == 0 for i, _ in recs.values()), set=sets.get(next(iter(recs)), "all")))
    most = max((c["streams"] for c in calls if c), default=0)
    prefills = [e["start_ns"] for e in serve if "prefill" in e["name"]]
    out = []
    for c, after in zip(calls, [*calls[1:], None]):
        if not c or c["streams"] < most or c["joining"]:
            continue
        c["follows"] = bool(after and after["streams"] == most and not after["joining"]
                            and not any(c["start"] < t < after["start"] for t in prefills))
        out.append(c)
    if not out:
        raise ValueError(f"{run}: no steady batched cycle")
    return out


def infos(run, rank, calls):
    """The calls as decode-cycle-report's infos on this rank's clock: (set, index, start, end, next start, (set, N), extra)."""
    rows = ops.jsonl(Path(run) / f"rank{rank}" / "serve-timeline.jsonl")
    ticks = {e["id"]: e for e in rows if e["name"] == "serve_spec_batch"}
    if any(c["tick"] not in ticks or ticks[c["tick"]]["bytes"] != c["streams"] for c in calls):
        raise ValueError(f"{run}: rank {rank} ran different calls")
    phases = defaultdict(dict)
    for e in rows:
        if e["name"].startswith("serve_spec_model_"):
            phases[e["id"]][e["name"][len("serve_spec_model_"):]] = e
    out = []
    for i, c in enumerate(calls):
        e = ticks[c["tick"]]
        # The phases are recorded when the model call has returned: their lengths, back to back, end there.
        mine, spans = phases[c["tick"]], []
        order = [p for p in ("begin", "verify", "prepare", "read", "settle", "draft", "finish") if p in mine]
        at = mine["begin"]["start_ns"]
        for p in reversed(order):
            spans.insert(0, (p, at - mine[p]["aux"] * 1000, at))
            at = spans[0][1]
        after = ticks[calls[i + 1]["tick"]]["start_ns"] if c["follows"] else None
        out.append((c["set"], i, e["start_ns"], e["end_ns"], after, (c["set"], c["n"]), dict(c, phases=spans)))
    return out


# --- one cycle --------------------------------------------------------------------------------------------------------

def evaluations(rows):
    """({buffer: when it was committed}, the evaluations in order): an evaluation's buffers end with the one that signals its event."""
    signals = {e["id"] for e in rows if e["name"] == "gpu_event_signal"}
    fresh = lambda: dict(ids=[], sums=[], fences=0, samples=False, dispatches=0)
    evals = [fresh()]
    for e in rows:
        if e["name"] == "tpc_encode":
            evals[-1]["sums"].append(e["id"])
        elif e["name"] == "gpu_fence_wait":
            evals[-1]["fences"] += 1
        elif e["name"] == "gpu_dispatch":
            evals[-1]["dispatches"] += 1
            evals[-1]["samples"] |= "leo_sample_" in e["op"]
        elif e["name"] == "gpu_commit":
            evals[-1]["ids"].append(e["id"])
            if e["id"] in signals:
                evals.append(fresh())
    return {e["id"]: e["end_ns"] for e in rows if e["name"] == "gpu_commit"}, evals


class Cycle:
    """The rows encoded in one period, its evaluations and which part of the cycle each buffer is."""

    def __init__(self, info, rows, spans):
        self.request, self.index, self.start, self.end, self.next, self.cls, self.call = info
        self.rows, self.phases = rows, self.call["phases"]
        self.committed, evals = evaluations(rows)
        self.part, self.layer, self.packet, self.layers, self.verify_sums = {}, {}, None, [], set()
        summed = [n for n, e in enumerate(evals) if e["sums"]]
        if len(summed) < LAYERS or summed[LAYERS - 1] - summed[0] != LAYERS - 1:
            return
        first, head = summed[0], summed[0] + LAYERS
        if head >= len(evals) or not evals[head]["fences"] or evals[head]["sums"]:
            return
        drafts = [n for n in summed if n > head]
        read = next((b for name, _, b in self.phases if name == "read"), self.end)
        for n, e in enumerate(evals):
            what = "inputs" if n < first else "verify" if n < head else "head" if n == head else "sampling" if e["samples"] else "other"
            if drafts and n >= drafts[0]:
                late = any(self.committed[i] > read for i in e["ids"])  # after the read: the rollback, then maybe a second draft
                what = "other" if late and not any(d <= n and self.committed[evals[d]["ids"][-1]] > read for d in drafts) else "draft"
            for i in e["ids"]:
                self.part[i] = what
                if what == "verify":
                    self.layer[i] = n - first
        self.layers = [[spans[i] for i in e["ids"] if i in spans] for e in evals[first:head]]
        self.verify_sums = {s for e in evals[first:head] for s in e["sums"]}
        ends = [spans[i][1] for i, what in self.part.items() if what in ("head", "sampling") and i in spans]
        self.packet = max(ends, default=None)

    def where(self, e):
        """The table row that an encoded row counts in: its layer's type, or its part."""
        part = self.part.get(e["id"], "other")
        return TYPE[self.layer[e["id"]]] if part == "verify" else PARTS[part]

    def layer_times(self):
        """[(ns, ns of it with the GPU idle)] per layer: from the end of one layer's last buffer to the end of the next one's."""
        if not self.layers or not all(self.layers):
            return None
        at, out = self.layers[0][0][0], []
        for mine in self.layers:
            end = max(b for _, b in mine)
            out.append((end - at, end - at - ops.covered(mine, at, end)))
            at = end
        return out


def copied(e):
    """A copy dispatch's (bytes written, whether it keeps the type, whether it fills); None for other kernels."""
    m = COPY.match(e["op"])
    if not m:
        return None
    types = m["types"]
    to = next((t for t in sorted(SIZES, key=len, reverse=True) if types.endswith(t) and types[:-len(t)] in SIZES), None)
    if to is None:
        return None
    per = int(m["per"]) if m["per"] else max(1, 8 // SIZES[to]) if m["wide"] else 1
    x, y, z = e["grid"]
    return x * y * z * per * SIZES[to], types == to + to, e["op"][0] == "s"


def graph_work(cycle):
    """({part or layer type: counts}, [(part, primitive, bytes) of the large copies]).

    A dispatch belongs to the primitive whose encoding contains it. A primitive without a dispatch only made a view.
    """
    work, large, op = defaultdict(Counter), [], None
    copies = 0  # of the current primitive
    key = cycle.where
    for e in cycle.rows:
        if e["name"] == "gpu_op":
            op, copies = e, 0
            c = work[key(e)]
            c["primitives"] += 1
            c["encoding ns"] += e["end_ns"] - e["start_ns"]
            if not e["bytes"]:
                c["slices, views" if e["op"] == "Slice" else "other views"] += 1
        elif e["name"] == "gpu_barrier":
            work[key(e)]["explicit barriers"] += 1
        elif e["name"] == "gpu_encoder_end":
            work[key(e)]["encoders"] += 1
        elif e["name"] == "gpu_commit":
            work[key(e)]["command buffers"] += 1
        elif e["name"] == "gpu_dispatch":
            k = key(e)
            c = work[k]
            c["dispatches"] += 1
            c["automatic barriers"] += e["aux"]
            inside = op["op"] if op and op["id"] == e["id"] and e["start_ns"] <= op["end_ns"] else None
            copy = copied(e)
            if inside is None:
                c["fence and coherence kernels"] += 1
            elif copy is None:
                kind = "Leo kernels" if inside in LEO else "quantized_matmul" if inside == "QuantizedMatmul" else "matmul" if inside == "Matmul" else "arithmetic and rest"
                c[kind] += 1
            else:
                size, same, fill = copy
                kind = "fills" if fill else "copies" if same else "type conversions"
                c[kind] += 1
                c[kind + " bytes"] += size
                if kind == "copies":
                    copies += 1
                    if size >= LARGE:
                        # The first of two copies in a SliceUpdate is the whole buffer: another handle kept it from being updated in place.
                        large.append((k, inside + (", not in place" if inside == "SliceUpdate" and op["bytes"] > 1 and copies == 1 else ""), size))
    return work, large


class Unfit(Exception):
    """Why one step, or one wait, cannot be taken apart."""

def releases(cycle, ids, spans, sets):
    """[(buffer, whether it spins, when the CPU stream released it)] of the waits encoded in the buffers `ids`."""
    out = []
    for e in cycle.rows:
        if e["name"] in ("gpu_event_wait", "gpu_fence_wait") and e["id"] in ids and e["id"] in spans:
            # Keys are reused: the last matching set before the buffer's end is the one it waited for.
            done = [t for t, value in sets.get(e["aux"], ()) if value >= e["bytes"] and cycle.start <= t <= spans[e["id"]][1]]
            if done:
                out.append((e["id"], e["name"] == "gpu_fence_wait", max(done)))
    return out


def merged(spans):
    """The union of (start, end) spans, as sorted disjoint ones."""
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = out[-1][0], max(b, out[-1][1])
        else:
            out.append((a, b))
    return out


def outside(start, end, holes):
    """What the disjoint sorted holes leave of [start, end]."""
    out = []
    for a, b in holes:
        if a < end and b > start:
            if a > start:
                out.append((start, a))
            start = max(start, b)
    return out + [(start, end)] if start < end else out


def first_sum(cycle):
    """From the proxy's sight of this rank's last doorbell of the cycle's first TP sum to its reaping the peer's last message."""
    ids = next((set(ids) for _, ids in single.sums(cycle)), ())
    rung = [e["start_ns"] for e in cycle.rows if e["name"] == "tpc_doorbell" and e["id"] in ids]
    came = [e["end_ns"] for e in cycle.rows if e["name"] == "tpc_recv_cqe" and e["id"] in ids]
    return max(came) - max(rung) if rung and came else None


def engram(cycle, spans, cpu, spins, sets):
    """{what: ns}: the CPU stream's Engram work, and how long the GPU waits for it, before a buffer starts or inside a running one."""
    out = {}
    tasks = {name: [(e["start_ns"], e["end_ns"]) for e in cpu if e["name"] == name and cycle.start <= e["start_ns"] < cycle.next] for name in ("engram_hash", "engram_rows")}
    for name, parts in (("engram_hash", ("math", "advice")), ("engram_rows", ("copy", "advice"))):
        if tasks[name]:
            out[f"CPU: {name}"] = sum(b - a for a, b in tasks[name])
            for part in parts:
                out[f"CPU: {name}, of it {part}"] = sum(e["end_ns"] - e["start_ns"] for e in cycle.rows if e["name"] == f"{name}_{part}" and e["start_ns"] >= cycle.start)
    if spins:
        mine = merged(x for i, part in cycle.part.items() if part == "inputs" for x in spins.get(i, ()))
        out["inputs: GPU spins, whole"] = sum(b - a for a, b in mine)
        for name, what in (("engram_rows", "while the CPU stream reads rows"), ("engram_hash", "while it hashes")):
            out[f"inputs: GPU spins {what}"] = sum(ops.covered(tasks[name], a, b) for a, b in mine)
    if (wait := first_sum(cycle)) is not None:
        out["layer 0: this rank waits for the peer at the first TP sum"] = wait
    for layer in ENGRAM:
        ids = [i for i, n in cycle.layer.items() if n == layer and i in spans]
        found = releases(cycle, ids, spans, sets)
        if not found or not cycle.layers[layer - 1]:
            continue
        holder, _, done = max(found, key=lambda x: x[2])
        name, start = f"layer {layer}: ", spans[holder][0]
        arrival = max(*(b for _, b in cycle.layers[layer - 1]), cycle.committed[holder])
        runs = max(start, arrival)
        out[name + "rows released, after the GPU's arrival"] = done - arrival
        out[name + "GPU waits before the buffer starts"] = max(0, min(start, done) - arrival)
        inside = max(0, done - runs)
        if spins and any(fence for _, fence, _ in found):
            inside = max(sum(b - a for i in ids for a, b in spins.get(i, ())), max((t for _, fence, t in found if not fence), default=0) - runs)
        out[name + "GPU waits inside the running buffer"] = inside
    return out


def probes(cycle, task):
    """What the trace's page probes took of a hash or a row read, at most: the time before each of its page advices, but for the hash's math. A row read's first
    one also holds the look-up in the retained rows, which production makes too."""
    a, b = task["start_ns"], task["end_ns"]
    mine = [e for e in cycle.rows if e["name"] in (task["name"] + "_math", task["name"] + "_advice") and a <= e["start_ns"] and e["end_ns"] <= b]
    total, at = 0, a
    for e in sorted(mine, key=lambda e: e["start_ns"]):
        if e["name"].endswith("_advice"):
            total += max(0, e["start_ns"] - at)
        at = e["end_ns"]
    return total


def rows_wait(cycle, layer, spans, cpu, runs, sets):
    """{what: ns}: how long the GPU waits because an Engram layer's rows are not there yet, and what it rests on. `runs`: {buffer: {compute pass from 0: its span}}.

    The GPU arrives at a buffer when every buffer of this layer and the one before that was encoded earlier has ended, and it is committed. From there on each
    pass that waits for rows of this layer waits from the end of the buffer's earlier passes to the release, or spins from its own begin to it. The wait is the
    union of these spans, so nothing counts twice. Raises Unfit when the trace does not show that a row read was waited for or was there in time."""
    if not runs:
        raise Unfit("no compute-pass rows")
    mine = sorted((e for e in cpu if cycle.start <= e["start_ns"] < cycle.next), key=lambda e: e["start_ns"])
    reads = [e for e in mine if e["name"] == "engram_rows"]
    # A read of each Engram layer follows the other: one pair for the whole call, or one per stream in builds before 2026-12-24. Those releases both of a
    # pair at once, after the second; since then each read has its own release.
    if not reads or len(reads) % len(ENGRAM) or any(a["id"] != b["id"] for a, b in zip(reads[::2], reads[1::2])):
        raise Unfit("the row reads are not one per Engram layer")
    own = reads[ENGRAM.index(layer)::len(ENGRAM)]
    hashed = [e for e in mine if e["name"] == "engram_hash" and e["start_ns"] < own[-1]["start_ns"]][-cycle.call.get("streams", 1):]
    if not hashed or not cycle.layers or not cycle.layers[layer - 1]:
        raise Unfit("no hash, or no layer, before the rows")
    buffers = [i for i, n in cycle.layer.items() if n == layer]
    ended, held = Counter(), defaultdict(list)
    for e in cycle.rows:
        if e["id"] in buffers:
            if e["name"] == "gpu_encoder_end":
                ended[e["id"]] += 1
            elif e["name"] in ("gpu_event_wait", "gpu_fence_wait"):
                held[e["id"], ended[e["id"]]].append(e)
    at, arrivals = max(b for _, b in cycle.layers[layer - 1]), {}
    for i in buffers:
        arrivals[i] = max(at, cycle.committed[i])
        at = max(at, spans.get(i, (0, 0))[1])
    waits, released, resumed = [], {}, 0
    for (i, n), some in held.items():
        passes = runs.get(i, {})
        if i not in spans or sorted(passes) != list(range(ended[i])) or n not in passes:
            raise Unfit("a buffer or a compute pass without its time")
        a, b = passes[n]
        free = max([arrivals[i], *(passes[m][1] for m in range(n))])
        for e in some:
            # Keys are reused. A wait is encoded only while its event is not set, so the set that ends it follows, or crosses the encoding.
            found = [t for t, value in sets.get(e["aux"], ()) if value >= e["bytes"] and cycle.start <= t <= spans[i][1]]
            done = min((t for t in found if t >= e["start_ns"]), default=max(found, default=None))
            if done is None:
                raise Unfit("a wait without its release")
            by = own[max(0, sum(r["end_ns"] <= done for r in reads) - 1) // len(ENGRAM)]
            if by["end_ns"] > done:
                raise Unfit("a wait that no row read of its layer released")
            released[by["start_ns"]] = max(done, released.get(by["start_ns"], 0))
            if e["name"] == "gpu_fence_wait":
                x, y = max(a, arrivals[i]), min(done, b)
            elif a < done - STAMP:
                raise Unfit("a pass that ran before its rows were there")
            else:
                x, y = free, min(done, a)
                resumed = max(resumed, a - done if x < y else 0)
            if x < y:
                waits.append((x, y, i))
    first = min((arrivals[i] for i in buffers if i in spans), default=None)
    if first is None or any(r["start_ns"] not in released and r["end_ns"] > first for r in own):
        raise Unfit("rows after the GPU's arrival, and no wait for them")
    ready = max(released.get(r["start_ns"], r["end_ns"]) for r in own)
    known = hashed[0]["start_ns"]
    probed = lambda t: sum(probes(cycle, e) for e in hashed + reads if known <= e["start_ns"] and e["end_ns"] <= t)
    whole = merged((x, y) for x, y, _ in waits)
    length = lambda some: sum(b - a for a, b in some)
    pages = [e for e in cycle.rows if e["name"] == "engram_rows_pages" and any(r["start_ns"] <= e["start_ns"] and e["end_ns"] <= r["end_ns"] for r in own)]
    others = [x for i, x in spans.items() if i not in {i for *_, i in waits} and whole and x[0] < whole[-1][1] and x[1] > whole[0][0]]
    return {"wait": length(whole), "before": length(merged((x, min(y, spans[i][0])) for x, y, i in waits if x < spans[i][0])),
            "without probes": length(merged((x, y - probed(y)) for x, y, _ in waits if x < y - probed(y))), "until it runs again": resumed,
            "beside other work": sum(ops.covered(others, a, b) for a, b in whole), "ready after the hash began": ready - known, "ready after the arrival": ready - first,
            "read": sum(r["end_ns"] - r["start_ns"] for r in own), "both reads": sum(r["end_ns"] - r["start_ns"] for r in reads), "probes": probed(ready),
            "pages resident": sum(e["aux"] for e in pages), "pages sampled": sum(e["bytes"] for e in pages)}


def rows_waits(cycle, spans, cpu, runs, sets):
    """{Engram layer: rows_wait, or why the trace does not tell}."""
    out = {}
    for layer in ENGRAM:
        try:
            out[layer] = rows_wait(cycle, layer, spans, cpu, runs, sets)
        except Unfit as why:
            out[layer] = str(why)
    return out


def idle_windows(cycle, before, spans, cpu, spins):
    """{what: ns} from the last draft to the verify, and at the head's gather."""
    out = {}
    of = lambda *what: [i for i, part in cycle.part.items() if part in what and i in spans]
    if spins:
        out["head: GPU spins on the gather"] = sum(b - a for i in of("head") for a, b in spins.get(i, ()))
    gathers = [e for e in cpu if e["name"] == "jaccl_all_gather" and e["end_ns"] <= cycle.packet and e["start_ns"] >= max(b for _, b in cycle.layers[-1])]
    if gathers:
        out["head: the gather itself"] = gathers[-1]["end_ns"] - gathers[-1]["start_ns"]
    end = max((spans[i][1] for i, part in before.part.items() if part == "draft" and i in spans), default=None)
    if end and of("verify"):
        out["draft's end to the verify's first GPU work"] = min(spans[i][0] for i in of("inputs", "verify")) - end
        out["draft's end to layer 0"] = min(spans[i][0] for i in of("verify")) - end
        out["draft's end to the host's read of the keep counts"] = cycle.phases[0][2] - end
        out["draft's end to the verify's first commit"] = min(cycle.committed[i] for i in of("inputs", "verify")) - end
    return out


def advised(cycle):
    """{"at the hash, weights": [madvise calls, ns in them], ...}. A trace row holds the calls of one tensor of a table, one per row of it."""
    out = defaultdict(lambda: [0, 0])
    for e in cycle.rows:
        if e["name"] in ("engram_hash_advice", "engram_rows_advice") and e["start_ns"] >= cycle.start:
            mine = out[("at the hash, " if "hash" in e["name"] else "at the row read, ") + ("weights", "scales")[e["id"] % 2]]
            mine[0] += e["bytes"]
            mine[1] += e["end_ns"] - e["start_ns"]
    return dict(out)


def measure(cycle, before, spans, cpu, spins, sets, runs):
    """What the tables take from one cycle; None when its evaluations are not the expected ones."""
    parts = single.classify(cycle, before, spans, cpu, spins)
    if parts is None:
        return None
    # The input buffers overlap: while one spins, the others only wait for it.
    holes = merged((a, b) for kind, _, a, b in parts if kind == "spin")
    parts = [x for part in parts for x in ([part] if part[1] != single.CHAIN["inputs"] else [(*part[:2], a, b) for a, b in outside(*part[2:], holes)])]
    buckets, overlap = single.partition(cycle.start, cycle.next, parts)
    assert sum(buckets.values()) == cycle.next - cycle.start
    work, large = graph_work(cycle)
    host = Counter({f"model call: {name}": b - a for name, a, b in cycle.phases})
    host["engine: all between two model calls"] = cycle.next - cycle.end
    host["encoding primitives (inside the model call)"] = sum(c["encoding ns"] for c in work.values())
    for e in cpu:
        if cycle.start <= e["start_ns"] < cycle.next:
            host[f"CPU stream: {single.CPU[e['name']]}"] += e["end_ns"] - e["start_ns"]
    counts = dict(single.counts(cycle), **{"of them in the verify": sum(ids[0] in cycle.verify_sums for _, ids in single.sums(cycle))})
    return dict(period=cycle.next - cycle.start, buckets=buckets, overlap=overlap, host=host, counts=counts, layers=cycle.layer_times(),
                windows=idle_windows(cycle, before, spans, cpu, spins), engram=engram(cycle, spans, cpu, spins, sets), advice=advised(cycle), work=work, large=large,
                rows=rows_waits(cycle, spans, cpu, runs, sets), first_sum=first_sum(cycle),
                n=cycle.call["n"], set=cycle.call["set"], drafts=cycle.call["drafts"], tokens=cycle.call["tokens"], detailed=any(e["name"] == "gpu_dispatch" for e in cycle.rows))


# --- plain steps ------------------------------------------------------------------------------------------------------

STEP = {"inputs": "GPU works: ids and Engram hash inputs", "verify": "GPU works: layers", "head": "GPU works: head", "pick": "GPU works: pick",
        "keys": "GPU works: index keys"}
FIRST_SUM, SUMS = "GPU spins for the peer: the step's first TP sum", "GPU spins for the peer: its other TP sums"
TASKS = {"engram_rows": "Engram's rows", "engram_hash": "Engram's hash", "jaccl_all_gather": "the logits' gather", None: "other CPU-stream work"}
SPINS, WAITS = "GPU spins for ", "GPU idle: committed, waits for "
RELEASED, BETWEEN = "GPU idle: committed, its wait released, not started", "GPU idle: in a running buffer, between or behind its passes"
STEP_ORDER = [*STEP.values(), FIRST_SUM, SUMS, *(how + what for how in (SPINS, WAITS) for what in TASKS.values()), single.OTHER, RELEASED, BETWEEN, single.QUEUED]
FAMILIES = ["works", "spins for the peer", "waits for the CPU stream", "off the chain", "idle otherwise"]
# Every row of the step's tables that rests on more than stamps of its own rank: work is a pass less the windows in which it is seen to spin, the transport's
# proxy only sees the doorbells and the peer's messages, and a comparison between the ranks needs their common clock.
PASSES = "GPU runs a compute pass, working or spinning"
OUT, CAME = "proxy: this rank's half of the first TP sum is out", "proxy: the peer's half of it is there"
WORKS = "GPU works: a pass less its seen spins"
KINDS = ("GPU spins for the peer, first sum", "GPU spins for the peer, other sums", "GPU waits for Engram, spinning or idle", "GPU waits for the gather, spinning or idle")
SPUN = ("the first TP sum: the GPU spins", "the other TP sums: the GPU spins")
BEFORE_OUT = ("the first TP sum: of it before the peer's half was out", "the other TP sums: of it before the peer's half was out")
BEFORE_CALL, CLOCK = "the logits' gather: of it before the peer called too", "± of the ranks' common clock"
WAITED = [f"layer {n}: {what}" for n in ENGRAM for what in ("rows released, after the GPU's arrival", "GPU waits before the buffer starts", "GPU waits inside the running buffer")]
WAITED += ["inputs: GPU spins, whole", "inputs: GPU spins while the CPU stream reads rows", "inputs: GPU spins while it hashes"]
SEEN = [*STEP.values(), FIRST_SUM, SUMS, *(how + what for how in (SPINS, WAITS) for what in TASKS.values())]
INFERRED = {*SEEN, *(f"{label} (second buffer)" for label in STEP.values()), WORKS, *KINDS, OUT, CAME, *SPUN, *BEFORE_OUT, BEFORE_CALL, CLOCK, *WAITED}
HOST = {"serve_batch_build": "builds the step", "serve_batch_pick_build": "builds the pick", "serve_batch_submit": "submits the pick",
        "serve_pick_read": "reads the last step's pick"}
REST = "the engine's rest"
ENCODED = {"gpu_op", "gpu_dispatch", "gpu_barrier", "gpu_encoder_end", "gpu_event_wait", "gpu_event_signal", "gpu_fence_wait", "gpu_commit",
           "gpu_commit_reason", "tpc_encode"}
SLACK = 100_000  # ns: a buffer signals its event before its end stamp, so the CPU stream may take up a pick that much before the pick's end
READ = 50_000  # ns that the host may see a pick before its buffer's end stamp
MOST_UNFIT = 0.1  # of a set's steps; with more, what is left stands for nothing
SLOW = batch.SLOW  # a slow step takes this many times its set's median


def family(label):
    return ("works" if label in STEP.values() else "spins for the peer" if label in (FIRST_SUM, SUMS) else "waits for the CPU stream"
            if label.startswith((SPINS, WAITS)) else "off the chain" if label == single.OTHER else "idle otherwise")


def step_tag(what):
    return "inference" if what in INFERRED else "direct"


def is_plain(run):
    """Whether the engine decoded batches plainly in this run."""
    text = (Path(run) / "rank0" / "serve-timeline.jsonl").read_text(encoding="utf-8")
    return '"serve_batch_submit"' in text and '"serve_spec_batch"' not in text


def steady_ticks(run, sets):
    """{set: its steady ticks in order, with each rank's host rows}. Steady (`inner`): this tick, the one before and the one after decode as many
    streams as ever, the same ones, and nothing prefills. The neighbours are in the lists too."""
    ranks, prefills = [], set()
    for r in (0, 1):
        ticks = defaultdict(lambda: dict(reads=[], sends=set()))
        for e in ops.jsonl(Path(run) / f"rank{r}" / "serve-timeline.jsonl"):
            if e["name"] == "serve_pick_read":
                ticks[e["id"]]["reads"].append((e["start_ns"], e["end_ns"]))
            elif e["name"] == "serve_event_send":
                ticks[e["id"]]["sends"].add(e["request_id"])
            elif e["name"] == "serve_batch_model" or e["name"] in HOST:
                ticks[e["id"]][e["name"]] = e["start_ns"], e["end_ns"], e["bytes"]
            elif "prefill" in e["name"]:
                prefills.add(e["id"])
        ranks.append(ticks)
    rows = [{i: t["serve_batch_submit"][2] for i, t in ticks.items() if "serve_batch_submit" in t} for ticks in ranks]
    if rows[0] != rows[1] or not rows[0]:
        raise ValueError(f"{run}: " + ("the ranks ran different batched steps" if any(rows) else "no batched plain step"))
    most, who = max(rows[0].values()), {i: t["sends"] for i, t in ranks[0].items()}
    full = lambda i: rows[0].get(i) == most == len(who[i]) and i not in prefills
    out = defaultdict(list)
    for i in filter(full, sorted(rows[0])):
        beside = [full(n) and who[n] == who[i] for n in (i - 1, i + 1)]
        names = {sets.get(q, "all") for q in who[i]}
        if len(names) > 1:
            raise ValueError(f"{run}: tick {i} mixes the sets {sorted(names)}")
        if any(beside):
            out[names.pop()].append(dict(tick=i, n=most, inner=all(beside), ranks=[t[i] for t in ranks]))
    if not any(c["inner"] for ticks in out.values() for c in ticks):
        raise ValueError(f"{run}: no steady plain step")
    return {name: ticks for name, ticks in out.items() if any(c["inner"] for c in ticks)}


class Step(Cycle):
    """One plain step: the rows that its tick encoded, and which part of the step each buffer is. Its evaluations: the ids and the Engram inputs; one per
    layer, the ones with TP sums; the index keys, where the layers left any of their work; the head with the gather, which waits for a fence, and the pick."""

    def __init__(self, info, rows, spans):
        self.request, self.index, self.tick, _, _, self.cls, self.call = info
        self.rows = [e for e in rows if e["name"] in ENCODED]
        self.committed, evals = evaluations(self.rows)
        self.part, self.layer, self.sum_in, self.layers, self.packet = {}, {}, {}, [], None
        self.passes, self.events, self.gather = Counter(), defaultdict(list), None  # events: {(buffer, pass from 0): what it waits for}
        summed = [n for n, e in enumerate(evals) if e["sums"]]
        if len(summed) != LAYERS or summed[-1] - summed[0] != LAYERS - 1:
            return
        first, behind = summed[0], summed[0] + LAYERS
        head = next((n for n in range(behind, len(evals)) if evals[n]["fences"]), None)
        if head is None or head > behind + 1 or evals[head]["samples"] != any(e["samples"] for e in evals):
            return
        for n, e in enumerate(evals):
            for i in e["ids"]:
                self.part[i] = "inputs" if n < first else "verify" if n < behind else "keys" if n < head else "head" if n == head else "other"
                if first <= n < behind:
                    self.layer[i] = n - first
            self.sum_in.update(dict.fromkeys(e["sums"], n - first))
        for e in self.rows:
            if e["name"] == "gpu_encoder_end":
                self.passes[e["id"]] += 1
            elif e["name"] == "gpu_event_wait":
                self.events[e["id"], self.passes[e["id"]]].append((e["aux"], e["bytes"]))
            elif e["name"] == "gpu_fence_wait" and self.part.get(e["id"]) == "head":
                self.gather = e["id"], self.passes[e["id"]], e["start_ns"]
        self.keys = any(e["dispatches"] for e in evals[behind:head])
        self.layers = [[spans[i] for i in e["ids"] if i in spans] for e in evals[first:behind]]
        if all(self.layers):
            self.packet = max((spans[i][1] for i, part in self.part.items() if part == "head" and i in spans), default=None)

    def where(self, e):
        part = self.part.get(e["id"], "other")
        if part == "verify":
            return TYPE[self.layer[e["id"]]]
        return PARTS["gathered" if part == "head" and e["start_ns"] <= self.gather[2] else "pick" if part == "head" else part]

    def follow(self, before, late):
        """Puts the step on the GPU's time, from the end of the last pick to the end of its own, with what `late` holds of it: rows of the CPU
        stream and the transport that came while it ran."""
        self.picked, self.start, self.next = before.packet, before.packet - SLACK, self.packet - SLACK
        self.rows += [e for e in late if (e["id"] in self.sum_in if e["name"] in timeline.TRANSPORT else self.start <= e["start_ns"] < self.next)]

    def summed(self, index):
        """[(layer, when the proxy saw this rank's last doorbell, when it had reaped the peer's last message)] of the TP sums, in encoding order."""
        at = lambda ids, name, key: max(index[i, name][key] for i in ids)
        return [(self.sum_in[ids[0]], at(ids, "tpc_doorbell", "start_ns"), at(ids, "tpc_recv_cqe", "end_ns")) for _, ids in single.sums(self)]


class Rank:
    """One rank's rows over a set's steady ticks."""

    def __init__(self, run, rank, name, ticks):
        self.ticks, infos = {c["tick"]: c["ranks"][rank] for c in ticks}, []
        for c in ticks:
            (a, b, _), after = self.ticks[c["tick"]]["serve_batch_model"], self.ticks.get(c["tick"] + 1)
            infos.append((name, c["tick"], a, b, after and after["serve_batch_model"][0], (name, c["n"]), dict(c, set=name)))
        self.first_use = {}
        rows = native(run, rank, infos[0][2] - 200_000_000, max(i[4] or i[3] for i in infos) + 200_000_000, self.first_use)
        steps, self.spans, self.cpu, self.spins = single.cycles_of(run, rank, infos, rows, Step)
        self.steps = {s.index: s for s in steps}
        self.cpu.sort(key=lambda e: e["end_ns"])
        self.cpu_ends = [e["end_ns"] for e in self.cpu]
        self.sets, self.runs = defaultdict(list), defaultdict(dict)
        for e in rows:
            if e["name"] in ("cpu_event_signal", "cpu_fence_set"):
                self.sets[e["id"]].append((e["start_ns"], e["bytes"]))
            elif e["name"] == "gpu_compute_pass":
                self.runs[e["id"]][e["bytes"] - 1] = e["start_ns"], e["end_ns"]
        if not self.runs:
            raise ValueError(f"{run}: no compute-pass rows: serve with LEO_TIMELINE_PASSES=1")
        self.transport = [e for e in rows if e["name"] in timeline.TRANSPORT]
        self.index = timeline.transport_index(self.transport)
        self.late = [e for e in rows if e["name"].startswith("engram") or e["name"] in timeline.TRANSPORT[1:]]
        self.late_at = [e["start_ns"] for e in self.late]
        self.host = sorted((a, b, what) for t in self.ticks.values() for key, what in HOST.items()
                           for a, b in (t["reads"] if key == "serve_pick_read" else [t[key][:2]] if key in t else ()))

    def task(self, done):
        """What the CPU stream had just finished when it released a wait."""
        i = bisect_right(self.cpu_ends, done + 20_000) - 1
        return TASKS.get(self.cpu[i]["name"] if i >= 0 and done - self.cpu_ends[i] < SLACK else None, TASKS[None])

    def step_spans(self, step):
        """([the (kind, label, start, end) spans of the step's buffers, pass by pass], {buffer: how long before the GPU came to it it was committed})."""
        out, leads, holes, at = [], {}, defaultdict(list), step.picked
        for i in step.part:
            holes[i] += [(a, b, SPINS + self.task(b)) for a, b in self.spins.get(i, ())]
        summed = step.summed(self.index)
        for i, layer in step.layer.items():
            holes[i] += [(a, b, SUMS if n else FIRST_SUM) for n, (of, a, b) in enumerate(summed) if of == layer and a < b]
        for i, part in step.part.items():
            if i not in self.spans:
                continue
            runs = self.runs.get(i, {})
            if sorted(runs) != list(range(step.passes[i])):
                raise Unfit("a compute pass without its time")
            if part == "other":
                out += [("other", single.OTHER, *run) for run in runs.values()]
                continue
            leads[i] = at - step.committed[i]
            ready = max(at, step.committed[i])
            for n in range(len(runs)):
                a, b = runs[n]
                for key, value in step.events.get((i, n), ()):
                    # The CPU stamps a release just after it: at most a little later than the pass begins.
                    done = min(a, max((t for t, v in self.sets.get(key, ()) if v >= value and step.start <= t <= a + 5_000), default=0))
                    if done > ready:
                        out += [("wait", WAITS + self.task(done), ready, done), ("wait", RELEASED, done, a)]
                out.append(("wait", BETWEEN if n else single.QUEUED, ready, a))
                free = [(a, b)]
                for x, y, label in sorted(holes[i]):
                    out += [("spin", label, max(x, p), min(y, q)) for p, q in free if max(x, p) < min(y, q)]
                    free = [piece for p, q in free for piece in outside(p, q, [(x, y)])]
                name = "pick" if part == "head" and (i, n) > step.gather[:2] else part
                out += [("chain", STEP[name], p, q) for p, q in free]
                ready = max(ready, b)
            out.append(("wait", BETWEEN, ready, self.spans[i][1]))
            at = max(at, self.spans[i][1])
        return out, leads

    def beside(self, step):
        """The spans of what ran meanwhile: other steps' buffers, the CPU stream, and the host."""
        a, b = step.picked, step.packet
        out = []
        for near, parts in ((self.steps[step.index - 1], ("other",)), (self.steps[step.index + 1], ("inputs", "verify", "keys", "head", "other"))):
            out += [("other", single.OTHER, *run) for i, part in near.part.items() for run in self.runs.get(i, {}).values() if part in parts and run[0] < b and run[1] > a]
        out += [("cpu", f"CPU stream: {single.CPU[e['name']]}", e["start_ns"], e["end_ns"]) for e in self.cpu if e["start_ns"] < b and e["end_ns"] > a]
        host = [x for x in self.host if x[0] < b and x[1] > a]
        out += [("host", f"host, {what}", x, y) for x, y, what in host]
        return out + [("host", f"host, {REST}", x, y) for x, y in outside(a, b, merged(x[:2] for x in host))]


def stages(step, runs):
    """[(stage, start, end)], one after the other over the step's whole time; a layer ends with its last buffer."""
    buffer, n, _ = step.gather
    ends = [("before layer 0", max(step.picked, min(a for a, _ in step.layers[0])))] + [(i, max(b for _, b in mine)) for i, mine in enumerate(step.layers)]
    if step.keys:  # what of them runs beside the head counts there
        ends.append(("index keys", max(ends[-1][1], min(run[0] for i, part in step.part.items() if part == "head" for run in runs.get(i, {}).values()))))
    out, at = [], step.picked
    for name, end in ends + [("head", runs[buffer][n][0]), ("gather", runs[buffer][n][1]), ("pick", step.packet)]:
        if end < at:
            raise Unfit("parts that overlap")
        out.append((name, at, end))
        at = end
    return out


def marks(step, t, summed):
    """{what: ns from the end of the last pick}, from there to the first Engram layers."""
    out = {"host: the tick that builds the step begins": step.tick, "host: layer 0's first buffer is committed": min(step.committed[i] for i in step.layer),
           "host: it has read the first stream's last pick": min(b for _, b in t.ticks[step.index]["reads"])}
    mine = [e for e in t.cpu if step.start <= e["start_ns"] < step.next]
    if hashed := [e for e in mine if e["name"] == "engram_hash"]:
        out.update({"CPU stream: Engram's hash begins": min(e["start_ns"] for e in hashed), "CPU stream: Engram's hash ends": max(e["end_ns"] for e in hashed)})
    rows = sorted((e["start_ns"], e["end_ns"]) for e in mine if e["name"] == "engram_rows")
    for layer, (a, b) in zip(ENGRAM, rows if len(rows) == len(ENGRAM) else ()):
        out.update({f"CPU stream: the rows of layer {layer} begin": a, f"CPU stream: the rows of layer {layer} are there": b})
    begins = {n: min(t.runs[i][0][0] for i, at in step.layer.items() if at == n and i in t.runs) for n in (0, *ENGRAM)}
    out.update({"GPU: layer 0 begins": begins[0], OUT: summed[0][1], CAME: summed[0][2]})
    for layer in ENGRAM:
        out.update({f"GPU: layer {layer - 1} ends": max(b for _, b in step.layers[layer - 1]), f"GPU: layer {layer} begins": begins[layer]})
    return {what: at - step.picked for what, at in out.items()}


def measure_step(step, t):
    """What the tables take from one step on one rank."""
    before, after = t.steps[step.index - 1], t.steps[step.index + 1]
    if None in (step.packet, before.packet):
        raise Unfit("unexpected evaluations")
    # The tick that builds a step reads the picks of the one before: so the evaluations and the ticks are paired right.
    if not before.packet < step.packet or before.packet > max(b for _, b in t.ticks[step.index]["reads"]) + READ:
        raise ValueError(f"tick {step.index}: its host read the last step's picks before the GPU had made them: the steps are not the ticks'")
    a, b = before.packet, step.packet
    step.follow(before, t.late[bisect_left(t.late_at, a - SLACK):bisect_left(t.late_at, b)])
    own, leads = t.step_spans(step)
    parts = own + t.beside(step)
    buckets, overlap = single.partition(a, b, parts, STEP_ORDER)
    if sum(buckets.values()) != b - a:
        raise ValueError(f"tick {step.index}: the buckets do not add up to the period")
    first = max(a, min((x for _, label, x, y in own if label == STEP["verify"] and y > a), default=b))
    where = {}
    for name, x, y in stages(step, t.runs):
        got, where[name] = single.partition(x, y, [p for p in parts if p[2] < y and p[3] > x], STEP_ORDER)[0], Counter()
        for label, ns in got.items():
            where[name][family(label)] += ns
    total = lambda *words: sum(ns for label, ns in buckets.items() if any(w in label for w in words))
    kinds = {PASSES: total("GPU works", "GPU spins"), WORKS: total("GPU works"),
             **dict(zip(KINDS, (buckets[FIRST_SUM], buckets[SUMS], total("Engram's rows", "Engram's hash"), total(TASKS["jaccl_all_gather"])))),
             "GPU idle, whatever for": total("GPU idle"), "of it with nothing committed: the host is late": total("GPU idle: host")}
    tick, model = t.ticks[step.index], lambda i: t.ticks[i]["serve_batch_model"][0]
    work, large = graph_work(step)
    host = {f"host: {what}": sum(y - x for x, y in (tick["reads"] if key == "serve_pick_read" else [tick[key][:2]] if key in tick else ())) for key, what in HOST.items()}
    whole = model(step.index + 1) - model(step.index)
    host[f"host: {REST}"] = whole - sum(host.values())
    host["host: encoding primitives (inside the build and the submit)"] = sum(c["encoding ns"] for c in work.values())
    for e in t.cpu:
        if step.start <= e["start_ns"] < step.next:
            host[f"CPU stream: {single.CPU[e['name']]}"] = host.get(f"CPU stream: {single.CPU[e['name']]}", 0) + e["end_ns"] - e["start_ns"]
    summed = step.summed(t.index)
    counts = dict(single.counts(step), **{"buffers committed after the GPU had run dry": sum(x < 0 for x in leads.values())})
    return dict(period=b - a, tick=whole, buckets=buckets, overlap=overlap, gap=single.partition(a, first, parts, STEP_ORDER)[0] if first > a else Counter(),
                kinds=kinds, where=where, host=host, counts=counts, marks=marks(step, t, summed),
                leads={"how long before the GPU came to it a buffer was committed: the least of a step": min(leads.values()),
                       "the same, layer 0's first buffer": next(x for i, x in leads.items() if i in step.layer)},
                engram={what: ns for what, ns in engram(step, t.spans, t.cpu, t.spins, t.sets).items() if "layer 0" not in what}, advice=advised(step),
                rows=rows_waits(step, t.spans, t.cpu, t.runs, t.sets), first_sum=first_sum(step),
                work=work, large=large, index=step.index)


# --- report -----------------------------------------------------------------------------------------------------------

both = lambda f: lambda x: " / ".join("—" if v is None else f(v) for v in x)
ms = lambda x: ops.num(x, 3)
one = lambda x: ops.num(x, 1)


def groups_of(cycles, bands):
    """[(label, test of a cycle)]: the bands of N, per set and over all of them."""
    out, names = [], list(dict.fromkeys(c["set"] for c in cycles))
    for s in names + [None] * (len(names) > 1):
        pre = f"{s or 'pooled'}: " if len(names) > 1 else ""
        out += [(f"{pre}N {lo}" + f"–{hi}" * (hi > lo), lambda n, name, s=s, lo=lo, hi=hi: s in (None, name) and lo <= n <= hi)
                for lo, hi in bands if any(s in (None, c["set"]) and lo <= c["n"] <= hi for c in cycles)]
    if not out:
        raise ValueError("no steady cycle in the wanted bands")
    return out


def across(title, groups, value, order=None, fmt=ms, tag=lambda what: "direct", note=None, first="", last=None):
    """A table with a row per name and a column per group, each cell both ranks' means. value(cycle) -> {name: number}."""
    cells = defaultdict(dict)
    for label, ranks in groups:
        for r, cycles in enumerate(ranks):
            total = Counter()
            for c in cycles:
                for what, x in value(c).items():
                    total[what] += x
            for what, x in total.items():
                cells[what].setdefault(label, [None, None])[r] = x / len(cycles)
    names = sorted(cells, key=lambda what: (order.index(what) if order and what in order else len(order or ()), -max(v or 0 for x in cells[what].values() for v in x)))
    if last:
        names = [n for n in names if n != last] + [last]
    rows = [dict(cells[what], what=what, tag=tag(what)) for what in names]
    return ops.table(title, [("what", first, str)] + [(label, label, both(fmt)) for label, _ in groups], rows, note)


def windows_table(title, which, groups, note, per="p50 / p95 / mean (share of the cycles above zero)", by_mean=False, tag=None):
    rows = []
    for what in dict.fromkeys(w for _, ranks in groups for cycles in ranks for c in cycles for w in c[which]):
        row = dict(what=what, tag=tag(what) if tag else "inference" if any(w in what for w in ("waits", "spins", "arrival", "beyond")) else "direct")
        for label, ranks in groups:
            xs = [[c[which][what] / 1e6 for c in cycles if what in c[which]] for cycles in ranks]
            if all(xs):
                row[label] = [[ops.quantile(x, 0.5), ops.quantile(x, 0.95), statistics.fmean(x), sum(v > 0 for v in x) / len(x)] for x in xs]
        rows.append(row)
    show = lambda x: "; ".join(f"{a:.3f} / {b:.3f} / {m:.3f} ({p:.0%})" for a, b, m, p in x)
    rows.sort(key=(lambda r: next((r[label][0][2] for label, _ in groups if label in r), 0)) if by_mean else lambda r: "layer 14" in r["what"])  # one layer after the other
    return ops.table(title, [("what", "", str)] + [(label, label, show) for label, _ in groups], rows,
                     f"{per}, rank 0; rank 1. {note}")


def advice_table(groups, unit="cycle"):
    rows = []
    for what in dict.fromkeys(k for _, ranks in groups for cycles in ranks for c in cycles for k in c["advice"]):
        cells = {label: [(*map(sum, zip(*(c["advice"].get(what, (0, 0)) for c in cycles))), len(cycles)) for cycles in ranks] for label, ranks in groups}
        for of, f in ((f"calls per {unit}", lambda n, ns, cycles: n / cycles), ("µs per call", lambda n, ns, cycles: ns / 1e3 / n if n else None),
                      (f"ms per {unit}", lambda n, ns, cycles: ns / cycles / 1e6)):
            rows.append(dict({label: [f(*x) for x in ranks] for label, ranks in cells.items()}, what=what, of=of, tag="direct"))
    return ops.table("Engram: madvise calls", [("what", "Kind", str), ("of", "", str)] + [(label, label, both(ms)) for label, _ in groups], rows,
                     "Rank 0 / rank 1. One call per row and tensor, traced or not.")


def waits_tables(groups, unit="cycle"):
    """The whole wait for the first Engram layer's rows, over every cycle whose trace tells it on both ranks, and what lies around it."""
    layer, other = ENGRAM
    waits, around = [], []
    for label, ranks in groups:
        fit = [i for i, c in enumerate(zip(*ranks)) if all(isinstance(x["rows"][layer], dict) for x in c)]
        for r, cycles in enumerate(ranks):
            why = Counter(c["rows"][layer] for c in cycles if isinstance(c["rows"][layer], str))
            row = dict(what=label, rank=str(r), n=len(fit), out=len(cycles) - len(fit), why="; ".join(f"{n} {x}" for x, n in why.items()) or None, tag="inference")
            waits.append(row)
            around.append(dict(what=label, rank=str(r), tag="inference"))
            if not fit:
                continue
            kept = [cycles[i] for i in fit]
            of = lambda key: [c["rows"][layer][key] / 1e6 for c in kept]
            mean, three = lambda key: statistics.fmean(of(key)), lambda key: [statistics.fmean(of(key)), ops.quantile(of(key), 0.5), ops.quantile(of(key), 0.95)]
            row.update(wait=mean("wait"), p50=ops.quantile(of("wait"), 0.5), p95=ops.quantile(of("wait"), 0.95), share=sum(x > 0 for x in of("wait")) / len(kept),
                       before=mean("before"), inside=mean("wait") - mean("before"), bare=mean("without probes"), again=mean("until it runs again"), beside=mean("beside other work"))
            late = [c["rows"][other]["wait"] / 1e6 for c in kept if isinstance(c["rows"][other], dict)]
            peer, sampled = [max(0, c["first_sum"]) / 1e6 for c in kept if c["first_sum"] is not None], sum(c["rows"][layer]["pages sampled"] for c in kept)
            around[-1].update(ready=three("ready after the hash began"), after=three("ready after the arrival"), read=mean("read"), both=mean("both reads"), probes=mean("probes"),
                              pages=sum(c["rows"][layer]["pages resident"] for c in kept) / sampled if sampled else None,
                              peer=statistics.fmean(peer) if peer else None, later=[statistics.fmean(late), len(late)] if late else None)
    share, trio = lambda x: f"{x:.0%}", lambda x: " / ".join(map(ms, x))
    return [ops.table(f"Engram, layer {layer}: how long the GPU waits for its rows, ms per {unit}", [
        ("what", "Class", str), ("rank", "rank", str), ("n", f"{unit}s", str), ("wait", "wait, mean", ms), ("p50", "p50", ms), ("p95", "p95", ms), ("share", f"{unit}s with a wait", share),
        ("before", "of it before the buffer starts", ms), ("inside", "inside it", ms), ("bare", "mean without the trace's probes", ms), ("again", "release to running again", ms),
        ("beside", "of the wait, other buffers ran", ms), ("out", "left out, on either rank", str), ("why", "left out on this one", str)], waits,
        f"Means over all {unit}s of the class, those without a wait as 0. The wait begins when all earlier buffers of layers {layer - 1} and {layer} have ended and the one with the wait "
        "is committed, and ends with the release of the last rows; its parts before and inside the buffer never overlap. Left out: the trace does not tell. Without the probes: the "
        "release moved up by all the time that the trace's page probes can have taken since the hash began, so the least that the wait can be; the look-up in the retained rows is in there too."),
            ops.table(f"Engram, layer {layer}: what lies around that wait, ms per {unit}", [
        ("what", "Class", str), ("rank", "rank", str), ("ready", "rows there after the hash began, mean / p50 / p95", trio), ("after", "rows there after the GPU's arrival, mean / p50 / p95", trio),
        ("read", f"CPU: read of layer {layer}", ms), ("both", "CPU: all row reads", ms), ("probes", "the trace's probes, at most", ms), ("pages", "its pages resident before, sampled", share),
        ("peer", "wait for the other Mac at the first TP sum", ms), ("later", f"wait for layer {other}'s rows, mean ({unit}s)", lambda x: f"{x[0]:.3f} ({x[1]})")], around,
        f"The same {unit}s. None of these is part of the wait above. Negative after the arrival: the rows were there first.")]


def load(run, client, most):
    """One run's steady cycles, measured: the same cycles for both ranks, what the sums' table needs, and the notes."""
    sets = {}
    if client:
        sets = {int(c["response_id"].rsplit("-", 1)[1]): c["set"] if c["kind"] == "stream" else c["kind"] for c in ops.jsonl(client)[1:] if c["response_id"]}
    calls = steady_calls(run, sets)
    found, calls = len(calls), calls[:most]
    calls[-1]["follows"] = calls[-1]["follows"] and found == len(calls)
    by_rank, left_out, transported, cycles0 = [], Counter(), [], None
    for r in (0, 1):
        mine = infos(run, r, calls)
        rows = native(run, r, mine[0][2] - 200_000_000, max(i[4] or i[3] for i in mine) + 200_000_000)
        cycles, spans, cpu, spins = single.cycles_of(run, r, [i for i in mine if i[4]], rows, Cycle)
        sets_at = defaultdict(list)
        runs = defaultdict(dict)
        for e in rows:
            if e["name"] in ("cpu_event_signal", "cpu_fence_set"):
                sets_at[e["id"]].append((e["start_ns"], e["bytes"]))
            elif e["name"] == "gpu_compute_pass":
                runs[e["id"]][e["bytes"] - 1] = e["start_ns"], e["end_ns"]
        known, got = {c.index: c for c in cycles}, {}
        for c in cycles:
            before = known.get(c.index - 1)
            if before is None:
                left_out["first of a window"] += r == 0
            elif (m := measure(c, before, spans, cpu, spins, sets_at, runs)) is None:
                left_out[f"rank {r}: unexpected evaluations"] += 1
            else:
                got[c.index] = m
        by_rank.append(got)
        transported.append([e for e in rows if e["name"] in timeline.TRANSPORT])
        if r == 0:
            cycles0 = [c for c in cycles if c.index in got]
            for c in cycles0:  # what the sums' table needs
                c.rows = [e for e in c.rows if e["name"] in ("tpc_encode", "gpu_dispatch")]
        del rows, cycles, known, spans, cpu, spins, sets_at, runs  # gigabytes, before the next rank's
    shared = [i for i in by_rank[0] if i in by_rank[1]]
    if not shared:
        raise ValueError(f"{run}: no cycle could be taken apart: {dict(left_out)}")
    notes = [f"Run `{Path(run).name}`: {len(shared)} steady cycles of {calls[0]['streams']} streams on both ranks. Traced: not production times.",
             "; ".join(f"{n} left out ({why})" for why, n in left_out.items() if n) or "No cycle left out."]
    if found > len(calls):
        notes.append(f"Only the first {len(calls)} of {found} steady cycles were read (--most).")
    return [[got[i] for i in shared] for got in by_rank], (cycles0, transported), notes


def whole_work(c):
    """A cycle's graph work over all its parts."""
    return {k + (" (MB)" if k.endswith("bytes") else ""): v / (1e6 if k.endswith("bytes") else 1) for k, v in sum(c["work"].values(), Counter()).items() if k != "encoding ns"}


def report(runs, most=200, bands=None):
    """runs: [(run directory, client file or None)]."""
    plain = {is_plain(run) for run, _ in runs}
    if len(plain) > 1:
        raise ValueError("runs of plain steps and of DSpark cycles are not pooled")
    if plain.pop():
        if bands:
            raise ValueError("a plain step has one row per stream: no --bands")
        return step_report(runs, most)
    loaded = [load(*x, most) for x in runs]
    data = [[c for x, _, _ in loaded for c in x[r]] for r in (0, 1)]
    tests = groups_of(data[0], bands or BANDS)
    groups = [(label, [[c for c in cycles if test(c["n"], c["set"])] for cycles in data]) for label, test in tests]
    time = lambda g: sum(c["period"] for c in g[1][0])
    main = max(groups, key=time)
    whole = sum(c["period"] for c in data[0])
    rows = [dict(what=label, n=len(g[0]), share=time((label, g)) / whole, period=[[f([c["period"] / 1e6 for c in x]) for f in
                 (statistics.fmean, statistics.median, lambda v: ops.quantile(v, 0.95))] for x in g], drafts=statistics.fmean(c["drafts"] for c in g[0]),
                 tokens=statistics.fmean(c["tokens"] for c in g[0]), tag="direct") for label, g in groups]
    tables = [ops.table("Cycles", [("what", "Class", str), ("n", "cycles", str), ("share", "time share", lambda x: f"{x:.1%}"),
                                   ("period", "period, mean / p50 / p95 ms, rank 0; rank 1", lambda x: "; ".join(" / ".join(map(ops.num, v)) for v in x)),
                                   ("drafts", "draft rows", ops.num), ("tokens", "tokens", ops.num)], rows)]
    scaled = lambda which: lambda c: {k: v / 1e6 for k, v in c[which].items()}
    ranked = [*single.CHAIN.values(), single.SPIN, single.OTHER, single.BEHIND_CPU, single.QUEUED]
    guess = lambda what: "inference" if what in (single.SPIN, single.BEHIND_CPU) else "direct"
    tables.append(across("The period, ms", groups, lambda c: dict(scaled("buckets")(c), **{"**period**": c["period"] / 1e6}), ranked, tag=guess, first="Bucket",
                         last="**period**", note="Means, rank 0 / rank 1. The buckets are exclusive and sum to the period; “unclassified” is the residual."))
    tables.append(across("Overlapped, not in the sum, ms", groups, scaled("overlap"), tag=guess, first="Ran at the same time"))
    tables.append(across("Host and CPU stream, wall ms", groups, scaled("host"), first="", note="Lengths of what ran, wherever it overlapped the GPU. The verify phase "
                         "builds the graph and encodes it; its part outside “encoding primitives” is mostly graph build. Traced, so the encoding is longer than in production."))
    tables.append(windows_table("Idle windows: the head's gather and the next verify, ms", "windows", groups, "From the last buffer of the draft carried in."))
    tables.append(windows_table(
        "Engram: the CPU stream's work, and the GPU's waits for it, ms", "engram", groups, "The GPU spins in the inputs' buffers, which count as busy. Advice: madvise, which "
        "production makes too; what math, copy and advice leave of a task is the trace's own page probes. The rank that is done sooner waits for the other one at layer 0's "
        "first TP sum. Arrival at a layer: the one before has ended and the buffer with the wait is committed. A wait shows before that buffer starts or inside it. No lines "
        "about a wait: the rows were there when the host encoded the layer, and that cycle is in no number of that line. The whole wait, over all cycles, is in the next table."))
    every = [(f"{s}: all N", [[c for c in cycles if c["set"] == s] for cycles in data]) for s in dict.fromkeys(c["set"] for c in data[0])]
    tables += waits_tables(groups + every)
    if any(c["advice"] for c in data[0]):
        tables.append(advice_table(groups))
    tables.append(ops.layer_table("GPU time by layer", [(label, [[c["layers"] for c in x if c["layers"]] for x in g]) for label, g in groups]))
    tables.append(across("Counts per cycle", groups, lambda c: c["counts"], fmt=one))
    notes = [n for _, _, some in loaded for n in some]
    if all(c["detailed"] for x in data for c in x):
        tables.append(across("Graph work per cycle", groups, whole_work, fmt=one, note="Copies: a copy kernel that keeps the type, bytes as written. Views: primitives that "
                             "encoded no dispatch, so slices among them copy nothing."))
        tables += work_tables(main)
    else:
        notes.append("No gpu_dispatch rows: no dispatch counts, and the sums' producers are unknown.")
    if not any("spins" in w for w in data[0][0]["windows"]):
        notes.append("No compute-pass rows: spins on CPU-stream tasks are inside the GPU buckets.")
    tables += sums_tables([sums for _, sums, _ in loaded], tests, main[0])
    return dict(report="batch-cycle", title="The batched cycle's period", run=str(runs[0][0]), notes=notes, tables=tables)


def lateness(steps, ranks):
    """Per rank {what: ns} of one step: its waits for the other Mac, and how much of each lies before the peer was ready. Without a common clock: None."""
    ids = list(steps[0].sum_in)
    try:
        lo, hi = timeline.alignment(*([t.index[i, name] for i in ids for name in ("tpc_post", "tpc_recv_cqe")] for t in ranks))[0]
    except ValueError:
        return None
    shift = (0, (lo + hi) / 2)  # to rank 0's clock
    out = []
    for r in (0, 1):
        mine, peer = (steps[x].summed(ranks[x].index) for x in (r, 1 - r))
        waits = [(max(0, came - ready), min(max(0, other + shift[1 - r] - ready - shift[r]), max(0, came - ready))) for (_, ready, came), (_, other, _) in zip(mine, peer)]
        row = {}
        for spun, before_out, some in zip(SPUN, BEFORE_OUT, (waits[:1], waits[1:])):
            row[spun], row[before_out] = sum(w for w, _ in some), sum(x for _, x in some)
        out.append(row)
    gathers = [[e for e in t.cpu if e["name"] == "jaccl_all_gather" and s.picked <= e["start_ns"] < s.packet] for s, t in zip(steps, ranks)]
    if all(len(x) == 1 for x in gathers):
        calls = [(x[0]["start_ns"] + s, x[0]["end_ns"] + s) for x, s in zip(gathers, shift)]
        for r in (0, 1):
            (a, b), (other, _) = calls[r], calls[1 - r]
            out[r].update({"the logits' gather: from its call to its result": b - a, BEFORE_CALL: min(max(0, other - a), b - a)})
    for row in out:
        row[CLOCK] = (hi - lo) / 2
    return out


def load_steps(run, client, most):
    """One plain run, per set: [(name, both ranks' measured steps, the steps left out for their time, what the sums' tables need, notes, the client's window)]."""
    sets, seen = {}, {}
    if client:
        sets = {int(c["response_id"].rsplit("-", 1)[1]): c["set"] if c["kind"] == "stream" else c["kind"] for c in ops.jsonl(client)[1:] if c["response_id"]}
        seen = batch.launch(f"{run}:{client}")["sets"]
    out = []
    for name, ticks in steady_ticks(run, sets).items():
        found = sum(c["inner"] for c in ticks)
        ticks = ticks[:most + 2]
        ranks, unfit, got = [Rank(run, r, name, ticks) for r in (0, 1)], Counter(), {}
        for c in (c for c in ticks if c["inner"] and {c["tick"] - 1, c["tick"] + 1} <= ranks[0].steps.keys()):
            steps = [t.steps[c["tick"]] for t in ranks]
            if list(steps[0].sum_in) != list(steps[1].sum_in):
                raise ValueError(f"{run}: tick {c['tick']}: the ranks encoded different TP sums")
            try:
                mine = [measure_step(s, t) for s, t in zip(steps, ranks)]
            except Unfit as why:
                unfit[str(why)] += 1
                continue
            for r, waits in enumerate(lateness(steps, ranks) or ()):
                mine[r]["peer"] = waits
            fresh = {k for t in ranks for k, at in t.first_use.items() if any(s.tick <= at < s.tick + m["tick"] for s, m in zip(steps, mine))}
            got[c["tick"]] = mine, fresh
        if sum(unfit.values()) > MOST_UNFIT * (len(got) + sum(unfit.values())) or not got:
            raise ValueError(f"{run}: {name}: {sum(unfit.values())} of {len(got) + sum(unfit.values())} steady steps could not be taken apart: {dict(unfit)}")
        middle = [statistics.median(m[r]["period"] for m, _ in got.values()) for r in (0, 1)]
        out_of = {i: (m, "first use of " + ", ".join(sorted(fresh)) if fresh else "slow") for i, (m, fresh) in got.items()
                  if fresh or any(x["period"] > SLOW * mid for x, mid in zip(m, middle))}
        kept = [m for i, (m, _) in got.items() if i not in out_of]
        if not kept:
            raise ValueError(f"{run}: {name}: no step without a first use or a stall")
        notes = [f"Run `{Path(run).name}`, {name}: {len(got)} steady steps of {ticks[0]['n']} streams on both ranks; "
                 f"{sum(why != 'slow' for _, why in out_of.values())} with a kernel's first use and {sum(why == 'slow' for _, why in out_of.values())} other slow ones are not in the means"
                 + "".join(f"; {n} left out ({why})" for why, n in unfit.items()) + "." + (f" Only the first {len(got) + sum(unfit.values())} of {found} steps were read (--most)." if found > most else "")]
        if missing := sum("peer" not in m[0] for m in kept):
            notes.append(f"{missing} steps of {name} have no common clock of the ranks and are not in the table of the waits for the other Mac.")
        keep = {m[0]["index"] for m in kept}
        for s in ranks[0].steps.values():  # what the sums' table needs
            s.rows = [e for e in s.rows if e["name"] in ("tpc_encode", "gpu_dispatch")]
        out.append(dict(name=name, data=[[m[r] for m in kept] for r in (0, 1)], left=[(i, m, why, middle) for i, (m, why) in out_of.items()],
                        sums=([s for i, s in ranks[0].steps.items() if i in keep], [t.transport for t in ranks]), notes=notes, client=seen.get(name)))
    return out


def steps_table(sets):
    """How long the steps took, by each rank's GPU, by its host's ticks and by the client."""
    rows = []
    for name, parts in sets.items():
        three = lambda xs: [statistics.fmean(xs), statistics.median(xs), ops.quantile(xs, 0.95)] if xs else None
        kept, left = [[c["period"] / 1e6 for p in parts for c in p["data"][r]] for r in (0, 1)], [m for p in parts for _, m, _, _ in p["left"]]
        firsts = sum(why != "slow" for p in parts for *_, why, _ in p["left"])
        at = lambda what, xs, **more: rows.append(dict(set=name, what=what, n=len(xs), ms=three(xs), tag="direct", **more))
        for r in (0, 1):
            at(f"GPU of rank {r}: from pick to pick", kept[r], out=f"{firsts} / {len(left) - firsts}")
            at(f"GPU of rank {r}, with the steps left out", kept[r] + [m[r]["period"] / 1e6 for m in left])
        at("host of rank 0: from tick to tick", [c["tick"] / 1e6 for p in parts for c in p["data"][0]])
        periods = [batch.periods(p["client"]) for p in parts if p["client"]]
        if periods:
            clean, every = ([c["period"] for w in periods for c in w if keep or not c["slow"]] for keep in (False, True))
            at("client: from burst to burst, without the slow ones", clean, out=f"— / {len(every) - len(clean)}", against=statistics.fmean(kept[0]) / statistics.fmean(clean) - 1)
            at("client, with them", every)
    return ops.table("Steps", [("set", "Set", str), ("what", "Measured by", str), ("n", "steps", str), ("out", "left out: first uses / slow", str),
                               ("ms", "mean / p50 / p95 ms", lambda v: " / ".join(map(ms, v))), ("against", "rank 0's GPU against it", lambda x: f"{x:+.1%}")], rows,
                     f"First use: a kernel ran for the first time in the process, on either rank, while the step was built, and may have been compiled then. Slow: over {SLOW} times the set's "
                     "median. The means below leave both out. The client's window is its own: from the last stream's first token to the first stream's end.")


def left_table(sets):
    rows = []
    for name, parts in sets.items():
        for p in parts:
            common = {k: statistics.median(c["buckets"][k] for c in p["data"][0]) for c in p["data"][0] for k in c["buckets"]}
            for i, m, why, middle in p["left"]:
                over = max(m[0]["buckets"], key=lambda k: m[0]["buckets"][k] - common.get(k, 0))
                rows.append(dict(set=name, tick=i, why=why, ms=[x["period"] / 1e6 for x in m], times=m[0]["period"] / middle[0], over=over,
                                 by=(m[0]["buckets"][over] - common.get(over, 0)) / 1e6, tag="direct"))
    return ops.table("Steps left out", [("set", "Set", str), ("tick", "tick", str), ("why", "Why", str), ("ms", "rank 0 / rank 1 ms", both(ms)), ("times", "times the median", ops.num),
                                        ("over", "rank 0's bucket that grew most", str), ("by", "by ms", ms)], rows)


def where_table(name, data):
    """The period by stage and layer type, each split by what the GPU did."""
    kinds = [("before layer 0", ("before layer 0",)), *ops.LAYERS, *[("index keys, before the head", ("index keys",))] * any("index keys" in c["where"] for c in data[0]), ("head", ("head",)), ("gather", ("gather",)), ("pick", ("pick",))]
    rows = []
    for what, parts in [*kinds, ("**the period**", tuple(p for _, some in kinds for p in some))]:
        row = dict(what=what, n=len(parts) if isinstance(parts[0], int) else None, tag="inference")
        for r, steps in enumerate(data):
            by = [statistics.fmean(sum(c["where"].get(p, {}).get(f, 0) for p in parts) for c in steps) / 1e6 for f in FAMILIES]
            row[f"r{r}"], row[f"by{r}"] = sum(by), by
            row[f"each{r}"] = sum(by) * 1e3 / row["n"] if row["n"] else None
        rows.append(row)
    return ops.table(f"{name}: where in the step, ms", [("what", "Part", str), ("n", "layers", str)] + [c for r in (0, 1) for c in (
        (f"r{r}", f"rank {r} ms", ms), (f"each{r}", "µs per layer", one), (f"by{r}", f"of it: {' / '.join(FAMILIES)}", lambda v: " / ".join(map(ms, v))))], rows,
        "Means per step; the parts follow each other and add up to the period. A layer runs from the end of the one before to the end of its own last buffer. The gather is the pass that "
        "spins for it, so it holds what is left of the half's way over the link when the head is done.")


def step_report(runs, most):
    """runs: [(run directory, client file or None)], all of plain decoding."""
    loaded = [x for run in runs for x in load_steps(*run, most)]
    sets = defaultdict(list)
    for x in loaded:
        sets[x["name"]].append(x)
    groups = [(name, [[c for p in parts for c in p["data"][r]] for r in (0, 1)]) for name, parts in sets.items()]
    scaled = lambda which: lambda c: {k: v / 1e6 for k, v in c[which].items()}
    per = "p50 / p95 / mean (share of the steps above zero)"
    tables = [steps_table(sets), left_table(sets),
              across("The period, ms", groups, lambda c: dict(scaled("buckets")(c), **{"**period**": c["period"] / 1e6}), STEP_ORDER, tag=step_tag, first="Bucket", last="**period**",
                     note="Means, rank 0 / rank 1. The buckets are exclusive and sum to the period: from the end of one step's pick on the GPU to the end of the next one's. "
                          "The GPU works while a compute pass runs that is not seen to spin: in the layers that rests on the transport proxy's stamps."),
              across("Overlapped, not in the sum, ms", groups, scaled("overlap"), tag=step_tag, first="Ran at the same time"),
              windows_table("What the GPU waits for, ms per step", "kinds", groups, "The first row is work and spins together; the table above adds up.", per, tag=step_tag)]
    tables += [where_table(name, data) for name, data in groups]
    tables += [across("Between two steps: from the last pick to layer 0's first work, ms", groups, lambda c: dict(scaled("gap")(c), **{"**in all**": sum(c["gap"].values()) / 1e6}),
                      STEP_ORDER, tag=step_tag, first="Bucket", last="**in all**", note="The part of the period before layer 0 works, by the same buckets."),
               windows_table("Between two steps: when what happens, ms after the last pick", "marks", groups, "Negative: before the pick was done. The doorbell and the peer's half are "
                             "seen by the transport's proxy.", "p50 / p95 / mean (share of the steps in which it came after the pick)", by_mean=True, tag=step_tag),
               windows_table("Waiting for the other Mac, ms per step", "peer", groups, "From the proxy's sight of this rank's own last doorbell of a sum until it reaped the peer's last "
                             "message: an upper bound of the spin, as the GPU sees the data before the proxy does, and its own add can overlap. Before the peer's half was out: the peer's last doorbell on a "
                             "common clock; the rest is the way over the link and the reaping. Work that runs beside a sum hides none of it.", per, tag=step_tag),
               windows_table("Engram: the CPU stream's work, and the GPU's waits for it, ms", "engram", groups, "The CPU stream takes up the last pick, hashes, then reads the rows of layer 1 and of "
                             "layer 14. Arrival at a layer: the one before has ended and the buffer with the wait is committed. Negative: the rows were there before the GPU. The "
                             "lines about a wait hold only the steps whose host encoded one; the next table holds all.", per, tag=step_tag),
               *waits_tables(groups, "step"),
               advice_table(groups, "step"),
               across("Host and CPU stream, wall ms", groups, scaled("host"), first="", note="Of the tick that built the step; the host's parts but “encoding” add up to a tick. The build holds MLX's "
                      "wait for a free place whenever more than ten tasks are in flight, so its length is not its work: a task is a command buffer that the limit of operations or elements ended, or "
                      "every tenth operation on the CPU stream, not an evaluation. Traced, so the encoding is longer than in production."),
               windows_table("Is the host late? ms", "leads", groups, "The GPU comes to a buffer when all before it have ended. Negative: it had run dry and the host was late.",
                             "p50 / p95 / mean (share of the steps in which the buffer was there in time)", tag=step_tag),
               across("Counts per step", groups, lambda c: c["counts"], fmt=one)]
    if any(c["counts"].get("dispatches") for c in groups[0][1][0]):
        tables.append(across("Graph work per step", groups, whole_work, fmt=one, note="Copies: a copy kernel that keeps the type, bytes as written. Views: primitives that encoded no dispatch."))
        for name, data in groups:
            tables += work_tables((name, data), "step", [PARTS[k] for k in ("inputs", "gathered", "pick", "keys", "other")])
    tests = [(name, lambda n, of, name=name: of == name) for name in sets]
    tables += sums_tables([x["sums"] for x in loaded], tests, max(groups, key=lambda g: sum(c["period"] for c in g[1][0]))[0], "step")
    notes = [n for x in loaded for n in x["notes"]] + [
        "Traced: not production times. A step is queued while the GPU runs the one before, so a tick of the host is not a step of the GPU: the tick that builds a step reads the picks of the one before.",
        "Direct: stamps of buffers, passes, commits and CPU tasks. Inference: every spin and its cause, so also work, which is a pass less its spins; whatever the transport's proxy saw; and whatever compares the ranks. A pass that waits for a CPU task spins until the task's fence is set; a TP sum spins between two "
        "observations of the transport's proxy; the CPU task that ended last before a release is taken for its cause."]
    return dict(report="batch-step", title="The batched plain step's period", run=str(runs[0][0]), notes=notes, tables=tables)


def work_tables(main, unit="cycle", parts=PARTS.values()):
    """The busiest class: graph work by layer type and part, and its large copies."""
    label, (cycles, _) = main
    each = {name: len(layers) for name, layers in ops.LAYERS}
    columns = ["primitives", "slices, views", "other views", "dispatches", "Leo kernels", "quantized_matmul", "matmul", "copies", "type conversions", "fills",
               "arithmetic and rest", "fence and coherence kernels", "automatic barriers", "explicit barriers", "encoders", "command buffers"]
    rows = []
    for k in [*each, *parts]:
        total = sum((c["work"].get(k, Counter()) for c in cycles), Counter())
        if not total:  # a part that this build does not have
            continue
        per = len(cycles) * each.get(k, 1)
        rows.append(dict(what=k, layers=each.get(k), mb=total["copies bytes"] / per / 1e6, converted=total["type conversions bytes"] / per / 1e6,
                         **{c: total[c] / per for c in columns}, tag="direct"))
    large = defaultdict(list)
    for i, c in enumerate(cycles):
        for k, op, size in c["large"]:
            large[k, op].append((size, i))
    copies = []
    for (k, op), xs in sorted(large.items(), key=lambda x: -sum(size for size, _ in x[1])):
        sizes, seen = [size / 1e6 for size, _ in xs], len({i for _, i in xs})
        copies.append(dict(what=k, op=op, share=seen / len(cycles), n=len(xs) / seen, size=statistics.median(sizes), most=max(sizes), tag="direct"))
    return [ops.table(f"{label}: graph work by layer type and part, rank 0", [("what", "Layer type or part", str), ("layers", "layers", str), *((c, c, one) for c in columns),
                                                                              ("mb", "copied MB", ms), ("converted", "converted MB", ms)], rows, f"Per layer and {unit}, or per part and {unit}."),
            ops.table(f"{label}: copies of {LARGE >> 10} KiB and more, rank 0", [
                ("what", "Layer type or part", str), ("op", "Primitive", str), ("share", f"{unit}s with one", lambda x: f"{x:.1%}"), ("n", f"per such {unit}", one),
                ("size", "MB each, median", ms), ("most", "largest", ms)], copies,
                f"A cache slot that outgrows its buffer is concatenated into a new one: a Concatenate in a few {unit}s only. SliceUpdate, not in place: the whole buffer was "
                "copied because something else still held it.")]


def sums_tables(launches, tests, main, unit="cycle"):
    """The TP sums on each link: over the classes, and by producer for the class `main`. launches: [(rank 0's cycles, both ranks' transport rows)]."""
    got, of, cycles = [single.transport(*x, by_link=True) for x in launches], {}, [c for mine, _ in launches for c in mine]
    for label, test in tests:
        of[label] = defaultdict(list)
        for (name, n), by in (x for launch in got for x in launch.items()):
            if test(n, name):
                for key, xs in by.items():
                    of[label][key] += xs
    med = lambda xs, i: statistics.median(x[i] for x in xs) / 1e3
    away = lambda xs: statistics.median(abs(x[2]) for x in xs) / 1e3
    lines = []
    for link in (0, 1):
        for what, f in ((f"sums per {unit}", None), ("rank 0 wait µs", lambda xs: med(xs, 0)), ("rank 1 wait µs", lambda xs: med(xs, 1)),
                        ("distance of the ranks µs", away), ("post to the peer's reap µs", lambda xs: med(xs, 3)), ("clock ± µs", lambda xs: med(xs, 4))):
            line = dict(link=str(link), what=what, tag="inference" if f else "direct")
            for label, test in tests:
                xs = [x for (_, at), some in of[label].items() if at == link for x in some]
                if xs:
                    line[label] = f(xs) if f else len(xs) / sum(test(c.call["n"], c.call["set"]) for c in cycles)
            lines.append(line)
    out = [ops.table("TP sums by link", [("link", "Link", str), ("what", "", str)] + [(label, label, ops.num) for label, _ in tests], lines,
                     "Medians over the sums that sent on the link. Wait: from the proxy's sight of the rank's own last doorbell until it reaped the peer's last message, an "
                     "observation by the proxy, not the arrival, and not GPU time. Distance: between the ranks' last doorbells.")]
    out.append(ops.table(f"{main}: TP sums by producer", [
        ("after", "After", str), ("link", "link", str), ("n", "sums", str), ("wait0", "rank 0 wait µs", ops.num), ("wait1", "rank 1 wait µs", ops.num),
        ("skew", "rank 1 − rank 0 ready µs", ops.num), ("away", "distance µs", ops.num), ("flight", "post to peer's reap µs", ops.num)],
        [dict(after=producer or "unknown (no gpu_dispatch rows)", link=str(link), n=len(xs), wait0=med(xs, 0), wait1=med(xs, 1), skew=med(xs, 2),
              away=away(xs), flight=med(xs, 3), tag="inference")
         for (producer, link), xs in sorted(of[main].items(), key=lambda x: (str(x[0][0]), x[0][1]))]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--client", metavar="CLIENT.jsonl")
    ap.add_argument("--json", action="store_true", help="the tables as JSON, unrounded")
    ap.add_argument("--most", type=int, default=200, help="steady cycles to read; 200 of eight streams take several GB of memory")
    ap.add_argument("--also", action="append", default=[], metavar="RUN_DIR:CLIENT.jsonl", help="another run whose cycles count too")
    ap.add_argument("--bands", metavar="LO-HI,...", help="classes of N, such as 16,17-20,17-24")
    a = ap.parse_args()
    bands = [(int(x.split("-")[0]), int(x.split("-")[-1])) for x in a.bands.split(",")] if a.bands else None
    rep = report([(a.run, a.client)] + [tuple(x.split(":", 1)) for x in a.also], a.most, bands)
    print(json.dumps(ops.plain(rep), ensure_ascii=False) if a.json else ops.markdown(rep), end="\n" if a.json else "")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as e:
        sys.exit(f"batch-cycle-report: {e}")
