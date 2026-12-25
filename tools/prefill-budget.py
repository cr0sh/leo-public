#!/usr/bin/env python3
"""The time budget of traced served prefill slices: where the GPU worked, where it did not, and what it waited for.

  tools/prefill-budget.py RUN_DIR [--client CLIENT.jsonl] [--requests 4,5] [--md OUT] [--json OUT] [--cache DIR]
                          [--allow-incomplete]
  tools/prefill-budget.py --self-test

RUN_DIR: `leoctl serve` with LEO_TIMELINE=1 LEO_TIMELINE_PASSES=1 (rows: crates/leo-mlx-sys/cpp/tp/timeline.h).
CLIENT: tools/prefill-profile.py's record of that run; it names the requests and pairs cold with warm. Traced numbers are
diagnostic, not served timings.

**Partition** (per request, rank and slice; exact to the nanosecond): slice = G + spin + idle. G is the union of the
compute encoders' envelopes without the encoders that only spin on a fence; an envelope holds its kernels' internal
stalls too. Command buffers are never used as busy time. Each stretch without G gets one cause per instant, from the
encoder that ends it: its latest prerequisite is a CPU release (shared event or fence) or its own buffer's commit.
 - Released by the CPU stream: what that stream was doing, task by task. It is one FIFO, so whatever runs ahead of the
   releasing task blocks it: the Engram row op (the wait for its staging job, page advice, the copy from the table's
   mapping of what the job lacked, and the other copy apart), the Engram and selection gathers, the retained copy,
   the rank sums. A collective is "peer late" until the other rank enters it (aligned clocks), and the `root` view
   books that part on what the peer's stream was doing instead.
 - Released by the commit: "host": the window (the host held in `eval` by the sum four halves back, booked on the CPU
   stream too), else graph build and encode; "start-up" before the slice's first encoder.
 - "hand-off": from the release (or commit) to the encoder's start; "drain": after the last encoder; "gap": every
   prerequisite was met before the stretch began (encoder changes, under 0.2 ms); "late": the same, but longer: the
   buffer was committed and released and the GPU still did not run it (why is not in the trace); "unknown": the rest.
Coincidence is not a cause: work the CPU stream does while the GPU is busy, or that did not release the encoder, is
not charged. Charges say what the GPU waited for, not what removing it would save.

**Halves.** A half-layer is the command buffers up to the one that hands its rank sum over, matched to pipeline.rs's
schedule of the slice's real chunks (their rows: read off the size of their sums). As in the code it begins with the
consumer (`leo_prefill_turn_project` or `hc_post`) of the chunk's previous sum. An encoder mixes kernels, so producer
ends and consumer starts are its bounds.

Tags in the report: [direct] read off the trace; [inference] needs the rules above.
"""

import argparse
import bisect
import importlib.util
import json
import pickle
import re
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

LAYERS, CHUNK, UNIT, WINDOW = 40, 4096, 128, 4
HELD = 300_000  # ns between two stamps of the encoding thread inside a half from which on it was held, not encoding
ENGRAM = {1: 2, 14: 20}  # Engram layer: the half that submits a split chunk's read of its rows (pipeline.rs `read_half`)
ROW_PARTS = {"engram_rows_wait": "waiting for its job", "engram_rows_advice": "page advice", "engram_rows_fallback": "mmap copy"}
SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)  # index sources: their selection evaluates inside the build
ENCODE = ("gpu_op", "gpu_dispatch", "gpu_fence_wait", "gpu_fence_update", "gpu_event_wait", "gpu_event_signal", "gpu_encoder_end")
OWN = {"gpu_encoder_wait", "engram_rows_pages", "engram_rows_queue", "engram_rows_staged", "engram_retain", "engram_read", *ROW_PARTS}
RX = re.compile(rb'"name":"(\w+)","start_ns":(\d+),"end_ns":(\d+),"id":(\d+),"bytes":(\d+),"aux":(\d+)')
MS = 1e6


def sibling():
    """tools/prefill-overlap-report.py: clock alignment, the two-chunk schedule, capture checks, interval helpers."""
    spec = importlib.util.spec_from_file_location("prefill_overlap_report", Path(__file__).with_name("prefill-overlap-report.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


por = sibling()
NAMES = por.KEEP | OWN
READ = NAMES | {*ENCODE, "gpu_op_name"}  # every other row of the capture is skipped


# ---- loading

def load(run, cache=None):
    """{rank: dict(R={name: sorted rows}, enc=[encode rows in file order], ops={name id: name}, serve=[...])}; a row is
    (start, end, id, bytes, aux), an encode row (kind, start, end, buffer, bytes, aux, extra)."""
    path = Path(cache) / f"{Path(run).name}.budget.pkl" if cache else None
    if path and path.exists():
        return pickle.loads(path.read_bytes())
    out = {}
    for r in (0, 1):
        rows, enc, ops = defaultdict(list), [], {}
        with open(Path(run) / f"rank{r}" / "native-timeline.jsonl", "rb") as f:
            for line in f:
                m = RX.search(line)
                name = m[1].decode()
                if name not in READ:
                    continue
                v = tuple(int(m[i]) for i in range(2, 7))
                if name == "gpu_op_name":
                    ops[v[2]] = json.loads(line)["op"]
                if name in ENCODE:
                    enc.append((name, *v, json.loads(line)["kernel"] if name == "gpu_dispatch" else None))
                if name in NAMES:
                    rows[name].append(v)
        for v in rows.values():
            v.sort()
        enc.sort(key=lambda e: e[1])  # stable: file order at a tie
        serve = [json.loads(x) for x in (Path(run) / f"rank{r}" / "serve-timeline.jsonl").read_text().splitlines()]
        out[r] = dict(R={k: rows[k] for k in NAMES}, enc=enc, ops=ops,
                      serve=[s for s in serve if s["name"] in ("serve_prefill_slice", "serve_cache_restore")])
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(out, 5))
    return out


# ---- the slice's shape

def chunks_of(sums, start, rows):
    """[(position, rows)] of a slice computing `rows` rows from `start`, from its rank sums in schedule order: a sum's bytes
    are its chunk's rows times one width. So the cuts are the traced ones, on the block grid or counted from a hit."""
    if not sums or len(sums) % (2 * LAYERS):
        raise ValueError(f"{len(sums)} rank sums for the {rows} rows from {start}, not {2 * LAYERS} a chunk")
    size = {}
    for (k, half, _), t in zip(por.schedule(len(sums) // (2 * LAYERS)), sums):
        if size.setdefault(k, t["row"][3]) != t["row"][3]:
            raise ValueError(f"the sum of chunk {k}, half {half} has {t['row'][3]} bytes, the chunk's first {size[k]}")
    width = sum(size.values()) // rows
    if not width or sum(size.values()) % rows or any(b % width for b in size.values()):
        raise ValueError(f"rank sums of {list(size.values())} bytes for the {rows} rows from {start}")
    out, at = [], start
    for k in sorted(size):
        out.append((at, size[k] // width))
        at += size[k] // width
    return out


def layer_type(i):
    if i < 2:
        return f"{i}" + (" (Engram)" if i else "") + " window only"
    if i in (2, 8):
        return "2, 8 KV + index source"
    if i == 14:
        return "14 source + Engram"
    if i < 20:
        return "plain ratio 2"
    return {20: "20 candidate source", 24: "24 index source"}.get(i, "28, 32, 36 index source" if i in (28, 32, 36) else "plain ratio 1")


def sum_class(steps, k):
    """Of step k = (chunk, half): (its class, the rows of the other chunk's halves between the sum and its consumer)."""
    chunk, half = steps[k]["chunk"], steps[k]["half"]
    nxt = next((j for j in range(k + 1, len(steps)) if steps[j]["chunk"] == chunk), None)
    between = [steps[j]["rows"] for j in range(k + 1, nxt)] if nxt else []
    size = lambda n: "full" if n >= CHUNK else "replay" if n == UNIT else "short"  # with a hit's replay in it: 4224
    me = size(steps[k]["rows"])
    if half == 2 * LAYERS - 1:
        return f"{me}: last half (consumed at once)", 0
    if not between:
        return f"{me}: nothing between ({'first' if half < 2 else 'last'} halves)", 0
    return f"{me} beside {size(max(between))}", max(between)


# ---- one rank

class Rank:
    def __init__(self, d):
        R = self.R = d["R"]
        self.commit = {e[2]: e[1] for e in R["gpu_commit"]}
        self.host = {}  # buffer: first encode stamp
        waits, contents, self.kernels = defaultdict(list), defaultdict(set), defaultdict(Counter)
        order, updates, signals = Counter(), defaultdict(list), []
        for kind, a, _, cb, n, aux, kernel in d["enc"]:
            self.host.setdefault(cb, a)
            key = cb, order[cb] + 1
            if kind == "gpu_encoder_end":
                order[cb] += 1
            elif kind == "gpu_op":
                if n:
                    contents[key].add("work")
                    self.kernels[key][d["ops"].get(aux, "?")] += n
            elif kind == "gpu_dispatch":  # its encoder's ordinal and its kernel's name; older captures have none
                name = d["ops"].get(kernel, "?")  # the fence spin is a dispatch of its own there
                contents[cb, n].add("spin" if name == "fence_wait" else "work")
                self.kernels[cb, n]["= " + name] += 1
            elif kind == "gpu_fence_update":
                contents[key].add("work")
                updates[aux, n].append((a, cb, key[1]))
            elif kind == "gpu_event_signal":
                signals.append((a, cb))
            else:
                waits[cb].append((key[1], kind, aux, n))
                if kind == "gpu_fence_wait":
                    contents[key].add("spin")
        self.stamps = sorted([e[1:3] for e in d["enc"]] + [e[:2] for e in R["gpu_commit"]])  # the encoding thread at work
        self.updates, self.signal_cb = updates, sorted(signals)
        released = defaultdict(list)  # (event or fence key, value): CPU stamps
        for e in R["cpu_event_signal"] + R["cpu_fence_set"]:
            released[e[2], e[3]].append(e[0])
        for v in released.values():
            v.sort()
        self.release_times = sorted(t for v in released.values() for t in v)
        # encoders: [start, end, buffer, ordinal, latest CPU release it waited for]
        self.spin, self.work, self.mixed, self.waiters = [], [], 0, defaultdict(list)
        for a, b, cb, ordinal, _ in R["gpu_compute_pass"]:
            rel = None
            for o, _, key, value in waits[cb]:
                if o <= ordinal:
                    v = released.get((key, value), [])
                    i = bisect.bisect_right(v, b) - 1  # the address is free again only after this buffer
                    if i >= 0:
                        rel = max(rel or 0, v[i])
                        self.waiters[v[i]].append(a)
            what = contents[cb, ordinal]
            self.mixed += what == {"spin", "work"}
            (self.spin if what == {"spin"} else self.work).append((a, b, cb, ordinal, rel))
        self.work.sort()
        self.starts = [e[0] for e in self.work]
        self.busy, self.spins = por.Cover([e[:2] for e in self.work]), por.Cover([e[:2] for e in self.spin])
        self.spin.sort()
        self.spin_ends = [e[1] for e in self.spin]  # spins of one queue do not nest
        self.passes = {(e[2], e[3]): e for e in self.work + self.spin}
        self.after = {(e[2], e[3]) for e in R["gpu_encoder_wait"]}  # (buffer, the buffer whose encoder it waits for)
        self.tasks = self.stream()
        self.task_starts = [t["s"] for t in self.tasks]
        self.row_parts = sorted((*e[:2], what) for k, what in ROW_PARTS.items() for e in R[k])

    def stream(self):
        """The CPU communication stream's tasks in order; a collective's ordinal pairs it with the peer's."""
        R = self.R
        raw = [(e[0], e[1], k, e) for k in ("engram_rows", "engram_retain", "jaccl_all_gather", "jaccl_all_sum") for e in R[k]]
        raw.sort(key=lambda t: t[:2])
        waits = R["cpu_fence_wait"]
        ends, out, seq, left = [w[1] for w in waits], [], 0, 0
        for s, e, kind, row in raw:
            t = dict(s=s, e=e, kind=kind, row=row, i=len(out), seq=None)
            if kind == "engram_rows":
                left = 2
            elif kind == "jaccl_all_gather":
                t["kind"], left = ("engram gather", left - 1) if left else ("selection gather", 0)
            elif kind == "jaccl_all_sum":
                t["kind"] = "rank sum"
            if kind.startswith("jaccl"):
                t["seq"], seq = seq, seq + 1
            # its input: the fence the stream waited for just before it, and the buffer that set it
            j = bisect.bisect_right(ends, s + 3000) - 1
            if j >= 0 and s - ends[j] < 100_000 and (not out or waits[j][1] >= out[-1]["e"]):
                up = [u for u in self.updates.get((waits[j][2], waits[j][3]), []) if u[0] <= waits[j][1]]
                if up:
                    t["set_at"], t["producer"], t["ordinal"] = up[-1]
            out.append(t)
        return out

    def producer_end(self, t):
        """When the encoder that hands `t` its input ended on the GPU: an upper bound, as it may hold later kernels."""
        e = self.passes.get((t.get("producer"), t.get("ordinal")))
        return min(e[1], t["s"]) if e else None

    def release(self, t):
        """The first release after task `t`: (time, start of the first encoder that waited for it)."""
        i = bisect.bisect_left(self.release_times, t["e"] - 1000)
        if i == len(self.release_times):
            return None, None
        at = self.release_times[i]
        nxt = self.tasks[t["i"] + 1]["s"] if t["i"] + 1 < len(self.tasks) else 1 << 62
        if at > max(nxt, t["e"] + 100_000):
            return None, None
        return at, min((s for s in self.waiters.get(at, []) if s >= at), default=None)


# ---- causes

ROW = {"engram_rows": "Engram row op", "engram_retain": "Engram retained copy", "engram gather": "Engram gather",
       "selection gather": "selection gather", "rank sum": "rank sum"}


class Causes:
    """Labels a stretch on rank `me`: [(from, to, cause, root cause, task or None)]."""

    def __init__(self, me, peer, to_me, to_peer):
        self.me, self.peer, self.to_me, self.to_peer = me, peer, to_me, to_peer
        self.meets = {t["seq"]: t for t in peer.tasks if t["seq"] is not None}

    def peer_start(self, t):
        p = self.meets.get(t["seq"])
        return min(max(t["s"], self.to_me(p["s"])), t["e"]) if p else t["s"]

    def row(self, r, t, a, b):
        """A row op's stretch, split into its traced parts and the rest (stage lookup, copy, scale decode)."""
        out, at = [], a
        for x in por.within(r.row_parts, t["s"], t["e"]):
            for lo, hi, what in ((at, x[0], "copy"), (max(at, x[0]), x[1], x[2])):
                lo, hi = max(lo, a), min(hi, b)
                if hi > lo:
                    out.append((lo, hi, f"Engram row op: {what}"))
                    at = hi
        if b > at:
            out.append((at, b, "Engram row op: copy"))
        return out

    def state(self, r, a, b):
        """What rank r's CPU stream did in [a, b), on r's clock: [(from, to, label, task)]."""
        i = max(0, bisect.bisect_right(r.task_starts, a) - 1)
        out, at = [], a
        while at < b:
            t = r.tasks[i] if i < len(r.tasks) else None
            if t is None or t["s"] >= b:
                out.append((at, b, None, t))
                break
            if t["s"] > at:
                out.append((at, t["s"], None, t))
                at = t["s"]
            if t["e"] > at:
                hi = min(b, t["e"])
                if t["kind"] == "engram_rows":
                    out += [(x, y, w, t) for x, y, w in self.row(r, t, at, hi)]
                else:
                    out.append((at, hi, ROW[t["kind"]], t))
                at = hi
            i += 1
        return out

    def waiting(self, a, b):
        """[a, b) spent waiting for the local CPU stream."""
        out = []
        for x, y, label, t in self.state(self.me, a, b):
            if label is None:  # nothing ran: the next task was not submitted yet, or its input was on its way
                sent = self.me.commit.get(t.get("producer")) if t else None
                if t and t["i"] and "producer" not in t and t["s"] - self.me.tasks[t["i"] - 1]["e"] < 100_000:
                    out.append((x, y, "hand-off to the CPU stream", "hand-off to the CPU stream", t))  # FIFO turnover
                    continue
                m = min(max(x, sent or x), y)
                if m > x:
                    out.append((x, m, "host: build and encode", "host: build and encode", t))
                if y > m:
                    what = "hand-off to the CPU stream" if sent else "unknown"
                    out.append((m, y, what, what, t))
                continue
            if t["seq"] is None:
                out.append((x, y, label, label, t))
                continue
            p = min(max(x, self.peer_start(t)), y)
            if y > p:
                out.append((p, y, f"{label}: transport", f"{label}: transport", t))
            if p > x:
                pa, pb = self.to_peer(x), self.to_peer(p)
                for u, v, what, pt in self.state(self.peer, pa, pb):
                    if what is None:
                        what = "GPU or host"
                    elif pt["seq"] is not None:
                        what = "earlier collective"
                    lo, hi = max(x, min(p, self.to_me(u))), max(x, min(p, self.to_me(v)))
                    if u <= pa:
                        lo = x
                    if v >= pb:
                        hi = p
                    if hi > lo:
                        out.append((lo, hi, f"{label}: peer late", f"peer's {what}", t))
        return sorted(out, key=lambda s: s[0])

    def stretch(self, a, b, enc, step, first):
        """[a, b) without productive GPU work, ended by encoder `enc`; `step`: its half; `first`: the slice's first."""
        rel, commit = enc[4] or 0, self.me.commit.get(enc[2], 0)
        i = bisect.bisect_right(self.me.spin_ends, b + 1000) - 1
        if i >= 0 and self.me.spin_ends[i] > a:  # it may follow a spin of an earlier encoder, and so that one's release
            spin = self.me.spin[i]
            if spin[2] == enc[2] or (enc[2], spin[2]) in self.me.after:
                rel = max(rel, spin[4] or 0)
        at = max(rel, commit)
        if at <= a:
            what = "gap: encoder change" if b - a < 200_000 else "late: ready, not started"
            return [(a, b, what, what, None)]
        at = min(at, b)
        tail = [(at, b, "hand-off to the GPU", "hand-off to the GPU", None)] if b > at else []
        if rel >= commit:
            return self.waiting(a, at) + tail
        label = "start-up: hash, build, encode" if first else "host: build and encode"
        held = min(max(a, step["free"]), at) if step and not first else a
        return (self.waiting(a, held) if held > a else []) + ([(held, at, label, label, None)] if at > held else []) + tail


# ---- one slice

def slice_steps(r, lo, hi, start, rows):
    """The slice's chunks, and its halves in schedule order: chunk, half, rows, start, sum task, buffers and host times."""
    sums = [t for t in r.tasks[bisect.bisect_left(r.task_starts, lo):bisect.bisect_left(r.task_starts, hi)] if t["kind"] == "rank sum"]
    chunks = chunks_of(sums, start, rows)
    order = por.schedule(len(chunks))
    first = min(cb for cb, h in r.host.items() if lo <= h < hi)
    steps, at, commit = [], first, lo
    for (k, half, _), t in zip(order, sums):
        if "producer" not in t:
            raise ValueError(f"no producer for the sum of chunk {k}, half {half}")
        i = bisect.bisect_left(r.signal_cb, (t["set_at"],))  # the eval that submitted the half ends with a signal
        end = max(t["producer"], r.signal_cb[i][1] if i < len(r.signal_cb) else 0)
        if end < at:
            raise ValueError("the halves' buffers are out of order")
        cbs = [c for c in range(at, end + 1) if c in r.host]
        done = max(r.commit.get(c, 0) for c in cbs)
        held = steps[-1 - WINDOW]["sum"]["e"] if len(steps) > WINDOW else 0  # `eval` of the sum four halves back
        free = max(commit, held) if steps else lo
        free = min(free, done)
        stamps = por.within(r.stamps, r.host[cbs[0]], done)
        build = max(0, stamps[0][0] - free)
        stalls = sum(b[0] - a[1] for a, b in zip(stamps, stamps[1:]) if a[1] >= free and b[0] - a[1] > HELD)
        steps.append(dict(chunk=k, half=half, rows=chunks[k][1], start=chunks[k][0], sum=t, cbs=(at, end), free=free, commit=done,
                          build=build, stalls=stalls, encode=done - free - build - stalls, blocked=max(0, held - commit)))
        at, commit = end + 1, done
    for k in range(len(steps)):
        steps[k]["cls"], steps[k]["mate"] = sum_class(steps, k)
    return chunks, steps


def budget(r, causes, lo, hi, steps):
    """The exact partition of [lo, hi) and its labelled stretches."""
    G = r.busy.measure(lo, hi)
    ends = [s["cbs"][1] for s in steps]
    out, first = [], True
    for a, b in por.complement(r.busy.iv, lo, hi):
        i = bisect.bisect_left(r.starts, b)
        enc = r.work[i] if i < len(r.work) and r.work[i][0] < hi else None
        if b == hi or enc is None:
            parts = [(a, b, "drain", "drain", None)]
        else:
            j = bisect.bisect_left(ends, enc[2])
            parts = causes.stretch(a, b, enc, steps[j] if j < len(steps) else None, first)
            first = False
        at = a
        for x, y, *_ in parts:
            if x != at:
                raise AssertionError(f"a hole or an overlap in a stretch: {at} != {x}")
            at = y
        if at != b:
            raise AssertionError("a stretch is not covered")
        out += parts
    none = sum(y - x for x, y, *_ in out)
    if none + G != hi - lo:
        raise AssertionError(f"{none} + {G} != {hi - lo}")
    spin = sum(r.spins.measure(x, y) for x, y, *_ in out)
    return dict(ms=(hi - lo) / MS, G=G / MS, spin=spin / MS, idle=(none - spin) / MS), out


def analyse(D, names, only=None):
    """{request: dict(name, temp, ranks={rank: dict(slices=[...])})} and the clock summary."""
    off, unc, clock = por.align(D)
    R = {r: Rank(D[r]) for r in (0, 1)}
    if [t["row"][3] for t in R[0].tasks if t["seq"] is not None] != [t["row"][3] for t in R[1].tasks if t["seq"] is not None]:
        raise ValueError("the ranks' collectives do not match one to one")
    base = off(D[0]["serve"][0]["start_ns"])
    up = lambda t: int(t + off(t + base))  # rank 1's clock to rank 0's
    down = lambda t: int(t - off(t))
    causes = {0: Causes(R[0], R[1], up, down), 1: Causes(R[1], R[0], down, up)}
    out = {}
    for q in sorted({s["request_id"] for s in D[0]["serve"]}):
        if only and q not in only:
            continue
        name, temp = names.get(q, (f"request {q}", "-"))
        res = out[q] = dict(name=name, temp=temp, ranks={})
        for r in (0, 1):
            mine = [s for s in D[r]["serve"] if s["request_id"] == q]
            slices = []
            for s in (s for s in mine if s["name"] == "serve_prefill_slice"):
                lo, hi = s["start_ns"], s["end_ns"]
                chunks, steps = slice_steps(R[r], lo, hi, s["aux"], s["bytes"])
                total, parts = budget(R[r], causes[r], lo, hi, steps)
                slices.append(dict(stalls=stalls(R[r], steps, lo, hi), lo=lo, hi=hi, start=s["aux"], rows=s["bytes"], chunks=chunks, total=total,
                                   causes=tally(parts, 2), roots=tally(parts, 3), parts=parts,
                                   halves=halves(R[r], steps, lo, hi), sums=sums(R[r], causes[r], steps, parts, lo),
                                   reads=reads(R[r], causes[r], steps, parts, lo, hi)))
            res["ranks"][r] = dict(slices=slices, gaps=gaps(R[r], slices))
    clock["mixed_spin_encoders"] = {r: R[r].mixed for r in R}
    return out, clock


def stalls(r, steps, lo, hi):
    """Of every wait inside a half's encoding: how long after the end of a command buffer it ended, ms."""
    ends = sorted(e[1] for e in r.R["gpu_command_buffer"] if e[0] and e[1] >= lo - 1_000_000_000 and e[0] < hi)
    commits, out = [s["commit"] for s in steps], []
    stamps = por.within(r.stamps, lo, hi)
    for a, b in zip(stamps, stamps[1:]):
        if b[0] - a[1] > HELD:
            j = bisect.bisect_left(commits, b[0] - 1)
            if j < len(steps) and a[1] > steps[j]["free"] and (not j or a[1] > commits[j - 1]):
                i = bisect.bisect_right(ends, b[0])
                out.append((b[0] - ends[i - 1]) / MS if i else 1e9)
    return out


def tally(parts, k):
    out = Counter()
    for p in parts:
        out[p[k]] += (p[1] - p[0]) / MS
    return dict(out)


def charged(parts, tasks):
    """Time without G charged to these tasks' own run (peer waits apart)."""
    ids = {t["i"] for t in tasks}
    mine = [p for p in parts if p[4] is not None and p[4]["i"] in ids]
    late = sum(p[1] - p[0] for p in mine if p[2].endswith("peer late"))
    held = sum(p[1] - p[0] for p in mine if not p[2].endswith("peer late") and not p[2].startswith(("host", "hand-off", "unknown")))
    return held / MS, late / MS


def halves(r, steps, lo, hi):
    """GPU time per half: `gpu_ms`, the union of its encoders, and `alone_ms`, the part no other half's encoder overlaps
    [direct]; `share_ms` gives an overlap to its halves in equal parts, so that the shares add up to G [inference]."""
    ends = [s["cbs"][1] for s in steps]
    mine = defaultdict(list)
    i = bisect.bisect_left(r.starts, lo)
    while i < len(r.work) and r.work[i][0] < hi:  # what follows the last half (the taps) gets index len(steps)
        j = bisect.bisect_left(ends, r.work[i][2])
        mine[j].append(r.work[i])
        i += 1
    covers = {j: por.Cover([e[:2] for e in v]) for j, v in mine.items()}
    alone, share = Counter(), Counter()
    events = sorted([(a, 1, j) for j, c in covers.items() for a, _ in c.iv] + [(b, -1, j) for j, c in covers.items() for _, b in c.iv])
    live, at = set(), 0
    for t, d, j in events:
        if len(live) == 1:
            alone[next(iter(live))] += t - at
        for x in live:
            share[x] += (t - at) / len(live)
        at = t
        live.add(j) if d > 0 else live.discard(j)
    if abs(sum(share.values()) - r.busy.measure(lo, hi)) > 1000:
        raise AssertionError(f"the halves' shares {sum(share.values())} are not G {r.busy.measure(lo, hi)}")
    out = []
    for j, s in enumerate(steps):
        kernels = Counter()
        for e in mine[j]:
            kernels.update(r.kernels[e[2], e[3]])
        named = {k[2:]: n for k, n in kernels.items() if k.startswith("= ")}
        out.append(dict(chunk=s["chunk"], half=s["half"], layer=s["half"] // 2, moe=s["half"] % 2 == 1, start=s["start"], rows=s["rows"],
                        mate=s["mate"], gpu_ms=covers[j].cum[-1] / MS if j in covers else 0, alone_ms=alone[j] / MS, share_ms=share[j] / MS, encoders=len(mine[j]),
                        kernels=named or dict(kernels), build_ms=s["build"] / MS, encode_ms=s["encode"] / MS,
                        stalled_ms=s["stalls"] / MS, window_ms=s["blocked"] / MS))
    return out


def sums(r, causes, steps, parts, lo):
    out = []
    for s in steps:
        t = s["sum"]
        ready, meet = r.producer_end(t), causes.peer_start(t)
        released, consumer = r.release(t)
        held, late = charged(parts, [t])
        out.append(dict(
            chunk=s["chunk"], half=s["half"], cls=s["cls"], bytes=t["row"][3], at_ms=(t["s"] - lo) / MS, ms=(t["e"] - t["s"]) / MS,
            skew_ms=(meet - t["s"]) / MS, transport_ms=(t["e"] - meet) / MS, exposed_ms=held, exposed_late_ms=late,
            hidden_ms=r.busy.measure(t["s"], t["e"]) / MS, queue_ms=max(0, t["s"] - ready) / MS if ready else None,
            handoff_ms=(consumer - t["e"]) / MS if consumer else None))
    return out


def reads(r, causes, steps, parts, lo, hi):
    """Every Engram read of the slice, in the order the halves submit them: staging, row op, gathers, retain."""
    want = [(s, t) for s in steps for t, half in enumerate(ENGRAM.values()) if s["half"] == half]
    mine = r.tasks[bisect.bisect_left(r.task_starts, lo):bisect.bisect_left(r.task_starts, hi)]
    rows = [t for t in mine if t["kind"] == "engram_rows"]
    gathers, kept = ([t for t in mine if t["kind"] == k] for k in ("engram gather", "engram_retain"))
    if len(rows) != len(want) or len(gathers) != 2 * len(want):
        raise ValueError(f"{len(rows)} row ops and {len(gathers)} gathers for {len(want)} Engram reads")
    out = []
    for i, ((s, table), t) in enumerate(zip(want, rows)):
        w, scale = gathers[2 * i: 2 * i + 2]
        keep = kept[i] if i < len(kept) else None
        job = [e for e in r.R["engram_read"] if e[2] == s["start"] and e[4] == table and lo - 10e9 < e[0] <= t["s"]]
        inside = lambda k: por.within(r.R[k], t["s"], t["e"])
        queued = [e for e in r.R["engram_rows_queue"] if t["s"] - 2000 <= e[1] <= t["s"] + 2000]
        staged, advice, pages, wait = (inside(f"engram_rows_{k}") for k in ("staged", "advice", "pages", "wait"))
        tasks = [t, w, scale] + ([keep] if keep else [])
        held, late = charged(parts, tasks)
        need = next(x for x in steps if x["chunk"] == s["chunk"] and x["half"] == 2 * [*ENGRAM][table])
        used = min((e[0] for e in r.work if need["cbs"][0] <= e[2] <= need["cbs"][1] and e[0] >= scale["e"]), default=None)
        out.append(dict(
            chunk=s["chunk"], start=s["start"], tokens=s["rows"], table=table, rows=t["row"][2],
            staging=[(job[-1][0] - lo) / MS, (job[-1][1] - lo) / MS] if job else None, staged_rows=job[-1][3] // 264 if job else 0,
            no_advice=bool(staged and staged[0][4]), from_mmap=staged[0][3] if staged else t["row"][2],
            wait_ms=(wait[0][1] - wait[0][0]) / MS if wait else None, wait_end=("done", "dropped", "deadline")[wait[0][3]] if wait else None,
            queue_ms=(queued[-1][1] - queued[-1][0]) / MS if queued else None,
            row=[(t["s"] - lo) / MS, (t["e"] - lo) / MS], row_ms=(t["e"] - t["s"]) / MS, row_cpu_ms=t["row"][4] / MS,
            advice_ms=sum(e[1] - e[0] for e in advice) / MS, advice_cpu_ms=sum(e[4] for e in advice) / MS, advice_calls=sum(e[3] for e in advice),
            sampled_resident=[sum(e[4] for e in pages), sum(e[3] for e in pages)],
            gather_ms=[(g["e"] - g["s"]) / MS for g in (w, scale)], gather_late_ms=[(causes.peer_start(g) - g["s"]) / MS for g in (w, scale)],
            retain_ms=(keep["e"] - keep["s"]) / MS if keep else None, ready=(scale["e"] - lo) / MS,
            used=(used - lo) / MS if used else None, exposed_ms=held, exposed_late_ms=late))
    return out


def gaps(r, slices):
    """Between a request's slices: last encoder's end, slice end, next slice's start, its first encoder's start."""
    out = []
    for x, y in zip(slices, slices[1:]):
        i = bisect.bisect_left(r.starts, y["lo"])
        end = max(e[1] for e in r.work[max(0, i - 400):i])
        out.append(dict(at=y["start"], gpu_ms=(r.work[i][0] - end) / MS, drain_ms=(x["hi"] - end) / MS, between_ms=(y["lo"] - x["hi"]) / MS,
                        start_ms=(r.work[i][0] - y["lo"]) / MS))
    return out


# ---- the report

GROUPS = [("Engram row op: wait", ["Engram row op: waiting for its job"]), ("Engram row op: advice", ["Engram row op: page advice"]),
          ("Engram row op: copy", ["Engram row op: copy", "Engram row op: mmap copy"]),
          ("Engram gathers, own", ["Engram gather: transport"]), ("Engram gathers, peer late", ["Engram gather: peer late"]),
          ("Engram retain", ["Engram retained copy"]), ("sum transport", ["rank sum: transport"]), ("sum, peer late", ["rank sum: peer late"]),
          ("selection gathers", ["selection gather: transport", "selection gather: peer late"]),
          ("hand-offs", ["hand-off to the GPU", "hand-off to the CPU stream"]), ("host", ["host: build and encode"]),
          ("start-up", ["start-up: hash, build, encode"]), ("drain", ["drain"]), ("encoder gaps", ["gap: encoder change"]),
          ("late: ready, not started", ["late: ready, not started"]), ("unknown", ["unknown"])]
n1 = lambda x: "-" if x is None else f"{x:.1f}"
n2 = lambda x: "-" if x is None else f"{x:.2f}"
med = lambda xs: statistics.median(xs) if xs else None


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1), *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def total(slices, key):
    out = Counter()
    for s in slices:
        out.update(s[key])
    return out


def report(res, clock, holes):
    L = ["# Time budget of traced prefill slices", "", f"Clock alignment, rank 1 to 0: uncertainty {clock['uncertainty_us']} µs; encoders holding "
         f"both a fence spin and work: {clock['mixed_spin_encoders']}. Milliseconds. {'INCOMPLETE CAPTURE: ' + '; '.join(holes) if holes else ''}", ""]
    known = {c for _, cs in GROUPS for c in cs}
    order = sorted((q for q in res if res[q]["temp"] != "warmup"), key=lambda q: (res[q]["name"], res[q]["temp"] == "warm"))
    L += ["## 1. Partition: slice = G + spin + idle; causes split spin + idle", "",
          "slice, G, spin, idle: direct. Causes: inference (latest proven blocker).", ""]
    rows, roots = [], []
    for q in order:
        for r, v in res[q]["ranks"].items():
            for label, part in [("all", v["slices"])] + ([(f"slice {i}", [s]) for i, s in enumerate(v["slices"])] if 1 < len(v["slices"]) < 4 else []):
                t, c = total(part, "total"), total(part, "causes")
                if set(c) - known:
                    raise AssertionError(f"unreported causes {set(c) - known}")
                rows.append([f"{res[q]['name']} {res[q]['temp']}", r, label, *(n1(t[k]) for k in ("ms", "G", "spin", "idle")),
                             *(n1(sum(c[k] for k in ks)) for _, ks in GROUPS)])
            roots.append((q, r, total(v["slices"], "roots")))
    L += md_table(["request", "rank", "part", "slice", "G", "spin", "idle", *(g for g, _ in GROUPS)], rows)
    names = sorted({k for _, _, c in roots for k in c if k.startswith("peer's")})
    L += ["Of the peer-late time, what the peer's CPU stream was doing (root view of the same milliseconds; inference):", ""]
    L += md_table(["request", "rank", *names], [[f"{res[q]['name']} {res[q]['temp']}", r, *(n1(c[k]) for k in names)] for q, r, c in roots])

    late = sorted(((p[1] - p[0]) / MS, f"{res[q]['name']} {res[q]['temp']}", r, i, (p[0] - s["lo"]) / MS) for q in order for r, v in res[q]["ranks"].items()
                  for i, s in enumerate(v["slices"]) for p in s["parts"] if p[2].startswith("late"))[::-1]
    L += [f"The {min(12, len(late))} longest of {len(late)} \"late\" stretches [direct]:", ""]
    L += md_table(["request", "rank", "slice", "at", "length"], [[n, r, i, n1(at), n2(d)] for d, n, r, i, at in late[:12]])

    L += ["## 2. Every Engram read", "", "Times from the slice's start. staging: job submitted to its last read; row op: start to end (CPU: its thread's); "
          "wait: for its staging job, and how that ended; advice: its `madvise` loops; no advice: the job had every row; late: waiting for the peer to enter; "
          "ready: scale gather's end; used: the first encoder "
          "of the Engram layer's half after that; exposed: time without G charged to this read's own tasks / to the peer being late in its gathers. All direct but `late` and `exposed`.", ""]
    for name in dict.fromkeys(res[q]["name"] for q in order):
        rows = []
        for q in (q for q in order if res[q]["name"] == name):
            for r, v in res[q]["ranks"].items():
                for x in (x for s in v["slices"] for x in s["reads"]):
                    rows.append((x["start"], x["table"], r, len(rows), [
                        f"{x['start']}+{x['tokens']} t{x['table']}", r, res[q]["temp"], x["rows"],
                        f"{x['staging'][0]:.0f} to {x['staging'][1]:.0f}" if x["staging"] else "none", "yes" if x["no_advice"] else "no", n1(x["queue_ms"]),
                        f"{x['row'][0]:.1f} to {x['row'][1]:.1f}", f"{x['row_ms']:.1f} ({x['row_cpu_ms']:.1f})",
                        f"{x['wait_ms']:.1f} ({x['wait_end']})" if x["wait_end"] else "-", f"{x['advice_ms']:.1f} ({x['advice_cpu_ms']:.1f})",
                        x["from_mmap"], " + ".join(map(n1, x["gather_ms"])), n1(sum(x["gather_late_ms"])), n1(x["retain_ms"]), n1(x["ready"]), n1(x["used"]),
                        f"{x['exposed_ms']:.1f} / {x['exposed_late_ms']:.1f}"]))
        L += [f"### {name}", ""]
        L += md_table(["chunk, table", "rank", "pages", "rows", "staging", "no advice", "queued", "row op", "wall (CPU)", "wait", "advice (CPU)", "rows from mmap",
                       "gathers", "late", "retain", "ready", "used", "exposed own / late"], [x[4] for x in sorted(rows)])

    L += ["## 3. Rank sums by class", "", "Medians, then totals. length = late + transport; hidden: under G; exposed: time without G charged to the sum's own "
          "transport / to the peer being late; queue: producer encoder's end to start; hand-off: end to the first encoder that waited for it.", ""]
    for q in order:
        by = defaultdict(list)
        for r, v in res[q]["ranks"].items():
            for s in v["slices"]:
                for x in s["sums"]:
                    by[x["cls"], r].append(x)
        L += [f"### {res[q]['name']} {res[q]['temp']}", ""]
        m = lambda v, k: n2(med([x[k] for x in v if x[k] is not None]))
        L += md_table(["class", "rank", "n", "length", "late", "transport", "queue", "hand-off", "Σ length", "Σ hidden", "Σ exposed own", "Σ exposed late"], [
            [c, r, len(v), *(m(v, k) for k in ("ms", "skew_ms", "transport_ms", "queue_ms", "handoff_ms")),
             *(n1(sum(x[k] for x in v)) for k in ("ms", "hidden_ms", "exposed_ms", "exposed_late_ms"))] for (c, r), v in sorted(by.items())])

    L += ["## 4. GPU time per half-layer", "", "Median ms. share: an overlap of n halves counts 1/n for each, so that all shares add up to G [inference]; alone: no other half's "
          "encoder ran; span: the union of the half's encoders [direct]. Encoders of two halves can overlap, so a span is not a cost. Full chunks beside a "
          "full chunk; both ranks.", ""]
    types = list(dict.fromkeys(layer_type(i) for i in range(LAYERS)))
    for q in order:
        hs = [(h, s) for v in res[q]["ranks"].values() for s in v["slices"] for h in s["halves"]]
        full = [h for h, _ in hs if h["rows"] == CHUNK == h["mate"]]
        G = sum(s["total"]["G"] for v in res[q]["ranks"].values() for s in v["slices"])
        L += [f"### {res[q]['name']} {res[q]['temp']}", ""]
        rows = []
        for t in types:
            row = [t]
            for moe in (False, True):
                v = [h for h in full if layer_type(h["layer"]) == t and h["moe"] == moe]
                row += [*(n2(med([h[k] for h in v])) for k in ("share_ms", "alone_ms", "gpu_ms")),
                        f"{sum(h['share_ms'] for h, _ in hs if layer_type(h['layer']) == t and h['moe'] == moe) / G:.1%}"]
            rows.append(row)
        L += md_table(["layers", "attention: share", "alone", "span", "of G, all chunks", "MoE: share", "alone", "span", "of G, all chunks"], rows)
        starts = sorted({h["start"] for h, _ in hs})
        if len(starts) > 1:
            size = {h["start"]: h["rows"] for h, _ in hs}
            pos = [[f"{s}+{size[s]}", *(n1(med([h["share_ms"] for h, _ in hs if h["start"] == s and not h["moe"] and layer_type(h["layer"]) == t])) for t in types),
                    n1(med([h["share_ms"] for h, _ in hs if h["start"] == s and h["moe"]])),
                    n1(sum(h["share_ms"] for h, _ in hs if h["start"] == s) / 2)] for s in starts]
            L += ["Attention half's share by chunk; the last column is the chunk's whole share of G (mean of the ranks):", ""]
            L += md_table(["chunk", *types, "MoE, all layers", "chunk"], pos)
    L += ["## 5. Host and slice gaps", "", "Per half, on the encoding thread: build: from the previous half's commit (or the drained sum four halves back, if later) to its first encode "
          "stamp; encode: the stamps, short gaps included [direct]; held inside: longer gaps between its stamps, where the thread waits inside `eval` (Σ over halves; "
          "`ends at a buffer`: how many of them end within 0.3 ms after one of this rank's command buffers completed); held by the window: `eval` of the sum "
          "four halves back [inference].", ""]
    rows, gap = [], []
    for q in order:
        for r, v in res[q]["ranks"].items():
            hs = [h for s in v["slices"] for h in s["halves"]]
            a, b = ([h for h in hs if h["moe"] == moe and (moe or h["layer"] not in SOURCES and h["half"])] for moe in (False, True))
            st = [x for s in v["slices"] for x in s["stalls"]]
            rows.append([f"{res[q]['name']} {res[q]['temp']}", r, len(hs), *(n1(sum(h[k] for h in hs)) for k in ("build_ms", "encode_ms", "stalled_ms", "window_ms")),
                         *(f"{n2(med([h['build_ms'] for h in x]))} + {n2(med([h['encode_ms'] for h in x]))}" for x in (a, b)), f"{sum(x < 0.3 for x in st)} of {len(st)}"])
            gap += [[f"{res[q]['name']} {res[q]['temp']}", r, g["at"], *(n2(g[k]) for k in ("gpu_ms", "drain_ms", "between_ms", "start_ms"))] for g in v["gaps"]]
    L += md_table(["request", "rank", "halves", "Σ build", "Σ encode", "Σ held inside", "Σ held by the window", "plain attention half: build + encode",
                   "MoE half: build + encode", "ends at a buffer"], rows)
    if gap:
        L += ["Slice changes [direct]: GPU gap = drain (last encoder to slice end) + between slices + start (to the first encoder).", ""]
        L += md_table(["request", "rank", "at", "GPU gap", "drain", "between", "start"], gap)
    return "\n".join(L)


def client_names(path, run):
    """{request number: (record id without its set, temp)} of a prefill-profile client file, which must be `run`'s."""
    start, *rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if start["run"] != run:
        raise SystemExit(f"{path} is of run {start['run']}, not {run}")
    return {int(v["response_id"].rsplit("-", 1)[1]): (v["id"].split("-", 1)[1], v["temp"]) for v in rows if v["event"] == "request"}


def as_json(res, clock, holes):
    clean = lambda s: {k: v for k, v in s.items() if k not in ("parts", "lo", "hi")}
    return dict(clock=clock, incomplete=holes, requests={q: dict(name=v["name"], temp=v["temp"], ranks={
        r: dict(gaps=w["gaps"], slices=[clean(s) for s in w["slices"]]) for r, w in v["ranks"].items()}) for q, v in res.items()})


# ---- self-test

def self_test():
    traced = lambda cuts: [dict(row=(0, 0, 0, 10240 * cuts[k], 0)) for k, _, _ in por.schedule(len(cuts))]
    # cold, a hit's replay and suffix on the block grid, and both slices of one cut from the hit
    for start, cuts in ((0, [4096, 4096]), (128896, [128, 2048, 4096, 2048]), (67456, [4224, 4096, 4096, 4096]), (83968, [4096, 904])):
        want = [(start + sum(cuts[:k]), n) for k, n in enumerate(cuts)]
        assert chunks_of(traced(cuts), start, sum(cuts)) == want, (start, cuts)
    whole, other = traced([4224, 4096]), traced([4224, 4096])
    other[7] = dict(row=(0, 0, 0, 10240, 0))
    for sums, rows in ((whole[:-1], 8320), ([], 8320), (other, 8320), (whole, 8321)):
        try:
            chunks_of(sums, 67456, rows)
        except ValueError:
            continue
        raise AssertionError(f"{len(sums)} sums taken for {rows} rows")
    steps = [dict(chunk=k, half=h, rows=(128, 2048, 4096, 2048)[k]) for k, h, _ in por.schedule(4)]
    cls = Counter(sum_class(steps, k)[0] for k in range(len(steps)))
    assert cls["replay: nothing between (first halves)"] == 2 and cls["short: last half (consumed at once)"] == 2, cls
    alone = sum(n for c, n in cls.items() if "nothing" in c or "at once" in c)
    assert cls["replay beside short"] == cls["short beside replay"] == 77 and (alone, sum(cls.values())) == (10, 320), cls

    # One rank: work [0, 10), then encoder 2 (buffer 2) at 30 waits for an event the CPU stream releases at 29 after
    # a row op [2, 20) with advice [3, 18), a gather [20, 26) the peer enters at 24, and a sum [26, 29).
    T = lambda x: int(x * MS) + 10 ** 9

    def rank(peer, shift=0, named=False, waits=False):
        at = lambda x: T(x) + shift
        R = {k: [] for k in NAMES}
        R["gpu_compute_pass"] = [(at(0), at(10), 1, 1, 4), (at(28), at(29.5), 2, 1, 4), (at(30), at(40), 2, 2, 4)]
        R["gpu_commit"] = [(at(-1), at(-.5), 1, 0, 1), (at(1), at(1.5), 2, 0, 1)]
        late = 24 if peer else 20
        R["engram_rows"] = [(at(2), at(late), 5, 100, 7)]
        R["engram_rows_advice"] = [(at(3), at(late - 2), 0, 5, 7)]
        if waits:  # the op of a split read whose job ran into the deadline
            R["engram_rows_wait"], R["engram_rows_advice"] = [(at(2), at(13), 5, 2, 0)], [(at(14), at(15), 0, 5, 1), (at(15), at(16), 1, 5, 1)]
            R["engram_rows_fallback"] = [(at(16), at(late - 1), 5, 100, 3)]
        R["jaccl_all_gather"] = [(at(late), at(26), 1, 64, 2)]
        R["jaccl_all_sum"] = [(at(26), at(29), 2, 64, 2)]
        R["cpu_event_signal"] = [(at(29), at(29), 77, 1, 0)]
        enc = [("gpu_op", at(-2), at(-1.5), 1, 1, 1, None), ("gpu_encoder_end", at(-1.4), at(-1.4), 1, 0, 0, None),
               ("gpu_fence_wait", at(1.1), at(1.1), 2, 1, 88, None), ("gpu_encoder_end", at(1.2), at(1.2), 2, 0, 0, None),
               ("gpu_event_wait", at(1.3), at(1.3), 2, 1, 77, None), ("gpu_op", at(1.35), at(1.4), 2, 1, 1, None), ("gpu_encoder_end", at(1.45), at(1.45), 2, 0, 0, None)]
        if named:
            enc += [("gpu_dispatch", at(-1.6), at(-1.6), 1, 1, 0, 2), ("gpu_dispatch", at(1.15), at(1.15), 2, 1, 0, 3), ("gpu_dispatch", at(1.37), at(1.37), 2, 2, 0, 2)]
            enc.sort(key=lambda e: e[1])
        return Rank(dict(R=R, enc=enc, ops={1: "K", 2: "kernel", 3: "fence_wait"}))

    shift = 5 * 10 ** 12
    a, b = rank(False), rank(True, shift)
    c = Causes(a, b, lambda t: t - shift, lambda t: t + shift)
    n = rank(False, named=True)
    assert (n.work, n.spin, n.mixed) == (a.work, a.spin, 0) and n.kernels[2, 2]["= kernel"] == 1, "named dispatches change the classes"
    assert [t["kind"] for t in a.tasks] == ["engram_rows", "engram gather", "rank sum"] and len(a.spin) == 1 and len(a.work) == 2
    tot, parts = budget(a, c, T(-3), T(41), [])
    got, root = tally(parts, 2), tally(parts, 3)
    assert abs(tot["G"] - 20) < 1e-9 and abs(tot["spin"] - 1.5) < 1e-9 and abs(tot["ms"] - 44) < 1e-9, tot
    want = {"start-up: hash, build, encode": 2.5, "hand-off to the GPU": .5 + 1, "Engram row op: page advice": 8, "Engram row op: copy": 2,
            "Engram gather: peer late": 4, "Engram gather: transport": 2, "rank sum: transport": 3, "drain": 1}
    assert {k: round(v, 6) for k, v in got.items()} == want, got
    assert abs(root["peer's Engram row op: page advice"] - 2) < 1e-6 and abs(root["peer's Engram row op: copy"] - 2) < 1e-6, root
    # the same with the wait [2, 13), a copy from the staging, advice [14, 16) and a copy from the mapping [16, 19 or 23)
    x, y = rank(False, waits=True), rank(True, shift, waits=True)
    parts = budget(x, Causes(x, y, lambda t: t - shift, lambda t: t + shift), T(-3), T(41), [])[1]
    want = {**{k: v for k, v in want.items() if "row op" not in k}, "Engram row op: waiting for its job": 3, "Engram row op: page advice": 2,
            "Engram row op: mmap copy": 3, "Engram row op: copy": 2}
    assert {k: round(v, 6) for k, v in tally(parts, 2).items()} == want, tally(parts, 2)
    root = {k: round(v, 6) for k, v in tally(parts, 3).items() if k.startswith("peer's")}
    assert root == {"peer's Engram row op: mmap copy": 3, "peer's Engram row op: copy": 1}, root
    assert set(want) <= {c for _, cs in GROUPS for c in cs}
    # the reads of a slice in the row ops' order: a chunk's layer 14 after the next chunk's layer 1
    order = [(k, layer) for k, h, _ in por.schedule(3) for layer, half in ENGRAM.items() if h == half]
    assert order == [(0, 1), (1, 1), (0, 14), (1, 14), (2, 1), (2, 14)], order

    # hidden: with the GPU busy all along, nothing is charged
    a.work.append((T(10), T(30), 3, 1, None))
    a.work.sort()
    a.starts, a.busy = [e[0] for e in a.work], por.Cover([e[:2] for e in a.work])
    assert set(tally(budget(a, c, T(0), T(40), [])[1], 2)) == set()

    with tempfile.TemporaryDirectory() as d:
        client = Path(d) / "c.jsonl"
        client.write_text('{"event":"start","run":"r"}\n{"event":"request","id":"1a-x-0","temp":"cold","response_id":"chatcmpl-7"}\n')
        assert client_names(client, "r") == {7: ("x-0", "cold")}
        try:
            client_names(client, "other")
        except SystemExit:
            pass
        else:
            raise AssertionError("accepted another run's client file")
        # the rows read off a capture's file, and those skipped
        row = lambda name, id, bytes, aux, **more: json.dumps(
            dict(name=name, start_ns=5, end_ns=6, id=id, bytes=bytes, aux=aux, **more), separators=(",", ":")) + "\n"
        for r in (0, 1):
            (Path(d) / f"rank{r}").mkdir()
            (Path(d) / f"rank{r}" / "serve-timeline.jsonl").touch()
            (Path(d) / f"rank{r}" / "native-timeline.jsonl").write_text(
                row("gpu_op_name", 3, 0, 0, op="fence_wait") + row("gpu_dispatch", 2, 1, 0, kernel=3, grid=[1, 1, 1], tg=[1, 1, 1])
                + row("gpu_fence_wait", 2, 9, 88) + row("gpu_barrier", 2, 1, 0) + row("gpu_commit_reason", 2, 0, 1) + row("host_phase", 0, 0, 3)
                + row("jaccl_post_recv", 1, 64, 0))
        got = load(d)[1]
        assert got["ops"] == {3: "fence_wait"} and {k: v for k, v in got["R"].items() if v} == {"gpu_fence_wait": [(5, 6, 2, 9, 88)]}, got
        assert got["enc"] == [("gpu_dispatch", 5, 6, 2, 1, 0, 3), ("gpu_fence_wait", 5, 6, 2, 9, 88, None)], got["enc"]
    print("self-test ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?")
    ap.add_argument("--client")
    ap.add_argument("--requests", help="comma-separated request numbers (default: all)")
    ap.add_argument("--md")
    ap.add_argument("--json")
    ap.add_argument("--cache", help="directory for the parsed rows")
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.run:
        ap.error("RUN_DIR required")
    names = client_names(a.client, Path(a.run).name) if a.client else {}
    D = load(a.run, a.cache)
    holes = por.completeness(D)
    if holes and not a.allow_incomplete:
        raise SystemExit("incomplete capture (--allow-incomplete reports anyway): " + "; ".join(holes))
    res, clock = analyse(D, names, {int(x) for x in a.requests.split(",")} if a.requests else None)
    if a.json:
        Path(a.json).write_text(json.dumps(as_json(res, clock, holes)) + "\n")
    text = report(res, clock, holes)
    Path(a.md).write_text(text + "\n") if a.md else print(text)


if __name__ == "__main__":
    main()
