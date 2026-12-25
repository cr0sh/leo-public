#!/usr/bin/env python3
"""Tables of the decode operator profile (docs/ops.md, "Decode operator profile"), from one launch at a time.

  tools/decode-ops-report.py limits RUN_DIR              # buffer limits, commit cadence, live cycles
  tools/decode-ops-report.py boundary FILE.jsonl         # `probe boundary`: cost per boundary kind
  tools/decode-ops-report.py ops RUN_DIR                 # work, boundaries, sums, controls, closure
  tools/decode-ops-report.py ceilings RUN_DIR            # read, multiply and latency ceilings
  tools/decode-ops-report.py retention FILE.jsonl        # `probe retention`: how long lines that were read stay near
  tools/decode-ops-report.py lagged RUN_DIR              # `probe lagged`: two one-row chains against one two-row pass

--json: the tables as JSON, unrounded; --full (boundary, ceilings): also the long tables. Identical launches differ by 0.4-0.9 ms per cycle, so every difference is between arms
of one process, taken per round; a command reads one run and refuses failed byte checks, ranks that ran different
cases, and incomplete runs.

Intervals: 95 %, simultaneous over a table's rows and both ranks (studentized max-t bootstrap over blocks of two
mirrored rounds). The half-width is the resolution; a difference inside it is "unresolved", not zero.
Tags: direct (a time or count as recorded), probe (an intervention's difference), control (a kernel production does
not run), logical (from byte or operation counts, not traffic), inference (combines rows that were not paired),
estimate (a static prediction).
"""
import argparse
import importlib.util
import json
import math
import random
import re
import statistics
import sys
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import combinations
from operator import mul
from pathlib import Path

DRAWS = 2000
MIN_BLOCKS = 6  # with fewer, an interval says nothing
# What may differ between the ranks, besides every *_us (rank 1 pads the Engram rows natively).
RANK_LOCAL = {"rank", "reason", "calls", "window_ns", "ms", "bytes", "inputs", "outputs", "native_members", "groups", "copied_bytes",
              "difference", "mlx_active_bytes", "prepared_s"}  # `difference`: only in records of 2026-12-23 and before


# --- statistics -------------------------------------------------------------------------------------------------------

def quantile(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    i = int(k)
    return xs[i] + (xs[min(i + 1, len(xs) - 1)] - xs[i]) * (k - i)


def intervals(series, draws=DRAWS, seed=1):
    """{name: {unit: value}} -> {name: mean, half (width of the simultaneous 95 % interval), n, resolved}.

    The units (blocks) are resampled jointly, so arms measured in the same block stay paired.
    """
    units = sorted({u for s in series.values() for u in s})
    data = {}
    for name, s in series.items():
        if not s:
            continue
        m = statistics.fmean(s.values())
        dev = [s[u] - m if u in s else 0.0 for u in units]
        n = len(s)
        se = math.sqrt(sum(d * d for d in dev) / (n - 1) / n) if n > 1 else math.inf
        data[name] = (m, n, se, dev, [d * d for d in dev], None if n == len(units) else [float(u in s) for u in units])
    rng, worst = random.Random(seed), []
    noisy = [d for d in data.values() if 0 < d[2] < math.inf and d[1] >= MIN_BLOCKS]
    for _ in range(draws if noisy else 0):
        picks = Counter(rng.choices(range(len(units)), k=len(units)))
        w = [picks[i] for i in range(len(units))]
        top = 0.0
        for _, _, _, dev, sq, mask in noisy:
            n = len(units) if mask is None else sum(map(mul, w, mask))
            if n < 2:
                top = math.inf
                break
            m = sum(map(mul, w, dev)) / n
            var = (sum(map(mul, w, sq)) / n - m * m) / (n - 1)
            top = max(top, abs(m) / math.sqrt(var) if var > 1e-12 * m * m else math.inf if m else 0.0)
        worst.append(top)
    crit = sorted(worst)[math.ceil(0.95 * (draws + 1)) - 1] if worst else 0.0
    out = {}
    for name, (m, n, se, *_) in data.items():
        half = math.inf if n < MIN_BLOCKS else crit * se if se else 0.0
        out[name] = dict(mean=m, half=half, n=n, resolved=abs(m) > half)
    return out


def scaled(e, by):
    return dict(e, mean=e["mean"] * by, half=e["half"] * by) if e else None


def covered(spans, a, b):
    """How much of [a, b] the union of the spans covers."""
    total, at = 0, a
    for x, y in sorted(spans):
        x, y = max(x, at), min(y, b)
        if x < y:
            total, at = total + y - x, y
    return total


# --- input ------------------------------------------------------------------------------------------------------------

def jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            try:
                if line.strip():
                    out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: {e}") from e
    if not out:
        raise ValueError(f"{path}: empty")
    if any(x.get("digest_ok") is False for x in out):
        raise ValueError(f"{path}: a byte check failed (digest_ok false); nothing in this run is comparable")
    return out


def untimed(x):
    """`x` without its rank-local and measured fields, at any depth."""
    if isinstance(x, dict):
        return {k: untimed(v) for k, v in x.items() if k not in RANK_LOCAL and "us" not in k.split("_") and "ns" not in k.split("_")}
    return [untimed(v) for v in x] if isinstance(x, list) else x


def both_ranks(run, probe):
    """[rank 0's rows, rank 1's rows] of one launch; the ranks must have run the same cases in the same order."""
    ranks = [jsonl(Path(run) / f"rank{r}" / f"probe-{probe}.jsonl") for r in (0, 1)]
    for r, rows in enumerate(ranks):
        if any(x["rank"] != r for x in rows):
            raise ValueError(f"{run}: rank{r}'s file holds another rank's rows")
    what = [untimed(rows) for rows in ranks]
    if what[0] != what[1]:
        i = next((i for i, (a, b) in enumerate(zip(*what)) if a != b), min(map(len, what)))
        raise ValueError(f"{run}: the ranks disagree from record {i + 1}")
    return ranks


def snapshot_and_end(path, rows):
    """The two records that a complete launch has once."""
    found = [[x for x in rows if x["kind"] == k] for k in ("snapshot", "end")]
    if any(len(v) != 1 for v in found):
        raise ValueError(f"{path}: expected one snapshot and one end record: incomplete, or several launches")
    return found[0][0], found[1][0]


def native(run, rank, names, keep=None):
    """The named native timeline rows, by time; only these are parsed and kept, as a trace holds millions, and of these
    only what `keep` takes. Refuses an incomplete capture."""
    spec = importlib.util.spec_from_file_location("timeline_report", Path(__file__).with_name("timeline-report.py"))
    timeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(timeline)
    source, out = timeline.FILES[0], []
    with open(Path(run) / f"rank{rank}" / source, encoding="utf-8") as f:
        for line in f:
            name = line.split('"', 4)[3] if line.startswith('{"name"') else ""
            if name in names or name == "gpu_op_name" or name.startswith("timeline_"):
                event = json.loads(line)
                if name not in names or not keep or keep(event):
                    out.append(dict(event, source=source))
    timeline.validate_native(out, rank)
    timeline.name_ops(out)
    return sorted((e for e in out if e["name"] in names), key=lambda e: e["start_ns"])


class Run:
    """One decode-ops launch. An arm is (pass, arm, key, layers, setting)."""

    ENCODING = frozenset()  # more rows of the trace to hold, by buffer in `encoding`: {name: per rank {buffer: aux}}

    def __init__(self, path, gpu=False):
        self.path = str(path)
        self.ranks = both_ranks(path, "decode-ops")
        rows = self.ranks[0]
        self.snapshot, self.end = snapshot_and_end(path, rows)
        self.census = [x for x in rows if x["kind"] == "census"]
        self.unsupported = [x for x in rows if x["kind"] == "unsupported"]
        timed = [x for x in rows if x["kind"] == "time" and x["arm"] != "cycle"]
        self.traced = not any(x["trace"] == 0 for x in timed)
        self.arms, self.wall, self.windows = {}, ({}, {}), ({}, {})
        self.cycles = tuple([x for x in rows if x.get("arm") == "cycle" and x["trace"] == int(self.traced)]
                            for rows in self.ranks)
        for r, rows in enumerate(self.ranks):
            for x in rows:
                if x["kind"] != "time" or x["arm"] == "cycle":
                    continue
                arm = (x["pass"], x["arm"], x["key"], tuple(x["layers"]), x["setting"])
                if x["trace"] == 1 and "window_ns" in x:
                    self.windows[r][arm] = dict(zip(x["round"], x["window_ns"]))
                if x["trace"] != int(self.traced):
                    continue
                if arm in self.wall[r] or len(x["round"]) != len(set(x["round"])) or len(x["round"]) != len(x["wall_us"]):
                    raise ValueError(f"{path}: arm {arm} is recorded twice")
                self.wall[r][arm] = dict(zip(x["round"], x["wall_us"]))
                self.arms[arm] = x
        rounds = {tuple(sorted(w)) for w in self.wall[0].values()}
        if len(rounds) != 1:
            raise ValueError(f"{path}: the arms did not run in the same rounds")
        have = set(rounds.pop())
        self.blocks = self.pairs(have)
        self.dropped = len(have) - 2 * len(self.blocks)
        if not self.blocks:
            raise ValueError(f"{path}: no complete pair of rounds")
        self.gpu = self.gpu_times() if gpu else None
        # What arms are compared by: wall time and, from the traced rounds, GPU-busy time.
        self.series = {"wall": (self.wall, self.blocks)}
        if self.gpu:
            on = set.intersection(*(set(v) for v in self.gpu[0].values()))
            if self.pairs(on):
                busy = tuple({a: {n: x["busy"] for n, x in v.items()} for a, v in gpu.items()} for gpu in self.gpu)
                self.series["busy"] = busy, self.pairs(on)

    def keep(self, rank):
        """Which command buffers and dispatches of the trace to hold: all."""

    @staticmethod
    def pairs(rounds):
        """Rounds 2j and 2j + 1 mirror each other's order: a block is such a pair, and half a pair is left out."""
        return [(b, b + 1) for b in sorted(rounds) if b % 2 == 0 and b + 1 in rounds]

    def gpu_times(self):
        """Per rank {arm: {traced round: µs the GPU was busy, idle between its buffers, and before the first}}, from the
        command-buffer spans inside each arm's window; None without a trace."""
        if not self.windows[0] or not all((Path(self.path) / f"rank{r}" / "native-timeline.jsonl").exists() for r in (0, 1)):
            return None
        out, self.spans, self.dispatches, self.encoding = ({}, {}), [], [], {name: ({}, {}) for name in self.ENCODING}
        for r in (0, 1):
            rows = native(self.path, r, {"gpu_command_buffer", "gpu_dispatch", *self.ENCODING}, self.keep(r))
            for name, ranks in self.encoding.items():
                ranks[r].update({e["id"]: e["aux"] for e in rows if e["name"] == name})
            spans = {e["id"]: (e["start_ns"], e["end_ns"]) for e in rows if e["name"] == "gpu_command_buffer" and e["end_ns"] > e["start_ns"]}
            self.spans.append(spans)
            self.dispatches.append([e for e in rows if e["name"] == "gpu_dispatch"])
            order = sorted(spans.values())
            for arm, windows in self.windows[r].items():
                out[r][arm] = {}
                for n, (a, b) in windows.items():
                    # Everything is drained between arms, so a window's buffers are the arm's own.
                    mine = order[bisect_left(order, (a,)):bisect_left(order, (b,))]
                    if not mine:
                        raise ValueError(f"{self.path}: rank {r} has no GPU buffer in a traced {arm[1]} window")
                    first, last = mine[0][0], max(y for _, y in mine)
                    busy = covered(mine, first, last)
                    out[r][arm][n] = dict(busy=busy / 1e3, idle=(last - first - busy) / 1e3, lead=(first - a) / 1e3)
        return out

    def find(self, pass_, arm):
        return [a for a in self.arms if a[:2] == (pass_, arm)]

    def one(self, pass_, arm):
        found = self.find(pass_, arm)
        return found[0] if len(found) == 1 else None

    def combine(self, rank, terms, by="wall"):
        """{block: Σ coefficient × µs}, the terms taken in the same rounds."""
        values, blocks = self.series[by]
        walls = [(c, values[rank][a]) for c, a in terms]
        return {b[0]: sum(c * w[r] for c, w in walls for r in b) / 2 for b in blocks}

    def mean(self, rank, arm):
        return statistics.fmean(self.wall[rank][arm][r] for b in self.blocks for r in b)

    def notes(self):
        s, e = self.snapshot, self.end
        out = [f"Run `{Path(self.path).name}`: depth {s['depth']}, R = {s['rows']}, {s['draft_rows']} draft rows, position "
               f"{s['pos']}; {s['fidelity']}.",
               f"{len(self.blocks)} blocks of two mirrored rounds ({e['completed']} of {e['planned']} planned rounds ran"
               + (f"; {self.dropped} without a mirror are left out" if self.dropped else "") + ")."]
        if self.traced:
            out.append("**Diagnostic: every round was traced; these are not production times.**")
        return out


# --- output -----------------------------------------------------------------------------------------------------------

def num(x, digits=2):
    return "—" if x is None else "∞" if math.isinf(x) else f"{x:.{digits}f}"


def est(e, digits=2):
    if not e:
        return "—"
    mean = f"{e['mean']:{'' if e.get('absolute') else '+'}.{digits}f}"
    if math.isinf(e["half"]):
        return f"{mean} (few blocks)"
    return f"{mean} ± {e['half']:.{digits}f}" + ("" if e["resolved"] else " unresolved")


def table(title, columns, rows, note=None):
    """columns: (key, header, format); the rows are dicts and go to JSON whole, at full precision."""
    return dict(title=title, columns=columns, rows=rows, note=note)


def markdown(rep):
    out = [f"# {rep['title']}", "", *(f"- {n}" for n in rep["notes"])]
    for t in rep["tables"]:
        if not t["rows"]:
            continue
        cols = t["columns"] + [("tag", "Tag", str)]
        out += ["", f"## {t['title']}", ""]
        if t["note"]:
            out += [t["note"], ""]
        out += ["| " + " | ".join(h for _, h, _ in cols) + " |",
                "|" + "|".join("---" if f is str else "---:" for _, _, f in cols) + "|"]
        for row in t["rows"]:
            out.append("| " + " | ".join(f(row[k]).replace("|", "\\|") if row.get(k) is not None else "—"
                                         for k, _, f in cols) + " |")
    return "\n".join(out) + "\n"


def plain(x):
    """JSON has no infinity: null."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k != "columns"}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


# --- limits -----------------------------------------------------------------------------------------------------------

def cycle_contrast(cycles, setting, reference):
    """{cycle block: ms, setting - reference} over the classes both ran in that block; the cycles used of each side.

    A class is (depth, R, draft rows). The first cycle after a switch still sees the previous setting's work.
    """
    groups = defaultdict(list)
    for x in cycles:
        if x["since_switch"] > 0:
            groups[x["block"], x["setting"], (x["depth"], x["rows"], x["draft_rows"])].append(x["ms"])
    out, used = {}, [0, 0]
    for block in {b for b, _, _ in groups}:
        total = weight = 0.0
        for c in {c for b, s, c in groups if b == block and s == setting}:
            a, b = groups[block, setting, c], groups.get((block, reference, c))
            if not b:
                continue
            w = len(a) * len(b) / (len(a) + len(b))
            total += w * (statistics.fmean(a) - statistics.fmean(b))
            weight += w
            used[0] += len(a)
            used[1] += len(b)
        if weight:
            out[block] = total / weight
    return out, used


REFERENCE = "32:512"  # the served buffer limits


def limits(run):
    run, reference = Run(run), REFERENCE
    rows, series = [], {}
    for pass_ in ("verify", "draft"):
        arms = run.find(pass_, "limits") + run.find(pass_, "cadence")
        if not arms:
            continue
        ref = [a for a in arms if a[4] == reference and (a[1] == "limits" or not run.find(pass_, "limits") and a[2] == "1")]
        if not ref:
            raise ValueError(f"{run.path}: {pass_} has no arm at the reference {reference}")
        ref = ref[0]
        for a in arms:
            row = {"what": pass_, "setting": a[4], "every": a[2] if a[1] == "cadence" else "1 (served)", "n": len(run.blocks),
                   "is_reference": a == ref, "tag": "probe"}
            for r in (0, 1):
                row[f"ms{r}"] = run.mean(r, a) / 1e3
                if a != ref:
                    series[pass_, a, r] = scaled_units(run.combine(r, [(1, a), (-1, ref)]), 1e-3)
            row["arm"] = a
            rows.append(row)
    got = intervals(series)
    for row in rows:
        a = row.pop("arm")
        for r in (0, 1):
            row[f"d{r}"] = got.get((row["what"], a, r))
    tables = [table("Verify and draft passes against " + reference, [
        ("what", "Pass", str), ("setting", "OPS:MB", str), ("every", "Commit every n layers", str), ("ms0", "rank 0 ms", num),
        ("d0", "rank 0 Δ ms", lambda e: est(e, 3)), ("ms1", "rank 1 ms", num), ("d1", "rank 1 Δ ms", lambda e: est(e, 3)),
        ("n", "blocks", str)], rows, "Δ is setting − reference, per round; negative is faster.")]

    names = sorted({x["setting"] for x in run.cycles[0]} - {reference})
    parts = {(s, r): cycle_contrast(run.cycles[r], s, reference) for s in names for r in (0, 1)}
    got = intervals({k: v[0] for k, v in parts.items()})
    rows = [{"setting": s, "d0": got.get((s, 0)), "d1": got.get((s, 1)), "n": len(parts[s, 0][0]),
             "cycles": f"{parts[s, 0][1][0]} / {parts[s, 0][1][1]}", "tag": "probe"} for s in names]
    tables.append(table("Live cycles against " + reference, [
        ("setting", "OPS:MB", str), ("d0", "rank 0 Δ ms per cycle", lambda e: est(e, 3)),
        ("d1", "rank 1 Δ ms per cycle", lambda e: est(e, 3)), ("n", "cycle blocks", str),
        ("cycles", "cycles used, setting / reference", str)], rows,
        "Consecutive real cycles per setting, compared within a cycle block and a class (depth, R, draft rows); the first "
        "cycle after each switch is left out. The cycles differ in content, so these are noisier than the passes."))
    return dict(report="limits", title="Buffer limits and commit cadence", run=run.path,
                notes=run.notes(), tables=tables)


def scaled_units(units, by):
    return {u: v * by for u, v in units.items()}


# --- boundary ---------------------------------------------------------------------------------------------------------

def fit(ks, ys):
    """Least squares slope and intercept."""
    mk, my = statistics.fmean(ks), statistics.fmean(ys)
    slope = sum((k - mk) * (y - my) for k, y in zip(ks, ys)) / sum((k - mk) ** 2 for k in ks)
    return slope, my - slope * mk


# (what it is, plus case, minus case or None); a K-ladder adds one dispatch and one boundary per step.
STEPS = [
    ("dispatch, no barrier", "empty-indep", None),
    ("dispatch behind a barrier", "empty-dep", None),
    ("barrier", "empty-dep", "empty-indep"),
    ("encoder split instead of the barrier", "split-encoder", "empty-dep"),
    ("buffer split instead of the barrier", "split-buffer", "empty-dep"),
    ("one more dependent dispatch, payload fixed", "work-dep", None),
    ("encoder split instead of the barrier, payload fixed", "work-split-encoder", "work-dep"),
    ("buffer split instead of the barrier, payload fixed", "work-split-buffer", "work-dep"),
]


# The compact view's columns, by the steps above.
BRIEF = {"dispatch": "dispatch, no barrier", "barrier": "barrier", "encoder": "encoder split instead of the barrier",
         "buffer": "buffer split instead of the barrier", "payload": "one more dependent dispatch, payload fixed"}


def boundary(path, full=False):
    ladders, shapes, prints = defaultdict(dict), {}, []
    for x in jsonl(path):
        name = x["shape"]["name"]
        if x["kind"] == "fingerprint":
            prints.append({"what": f"{x['case']} {name} K={x['k']} {x['bytes']} B", "us": statistics.median(x["wall_us"]),
                           "spread": spread(x["wall_us"]), "tag": "direct"})
        elif x["kind"] == "boundary":
            if shapes.setdefault(name, x["shape"]) != x["shape"] or x["k"] in ladders[name, x["case"]]:
                raise ValueError(f"{path}: {name} {x['case']} K={x['k']} is recorded twice")
            ladders[name, x["case"]][x["k"]] = x["wall_us"]
    fits = {}
    for key, ladder in ladders.items():
        ks, reps = sorted(ladder), {len(v) for v in ladder.values()}
        if len(ks) < 2 or len(reps) != 1:
            raise ValueError(f"{path}: {key}: need two or more K with equal repetitions")
        slopes = [fit(ks, [ladder[k][i] for k in ks]) for i in range(reps.pop())]
        means = [statistics.fmean(ladder[k]) for k in ks]
        s, c = fit(ks, means)
        off, k = max((abs(y - s * k - c), k) for k, y in zip(ks, means))
        fits[key] = dict(slopes=[a for a, _ in slopes], intercept=c, off=off, off_k=k)
    rows, series = [], {}
    for name, shape in shapes.items():
        for what, plus, minus in STEPS:
            a, b = fits.get((name, plus)), fits.get((name, minus))
            if not a or minus and not b:
                continue
            reps = [x - y for x, y in zip(a["slopes"], b["slopes"])] if b else a["slopes"]
            # Repetitions 2j and 2j + 1 ran the kinds in mirrored order.
            series[name, what] = {j: (reps[2 * j] + reps[2 * j + 1]) / 2 for j in range(len(reps) // 2)}
            rows.append({"shape": name, "what": what, "grid": "×".join(map(str, shape["grid"])), "tg": "×".join(map(str, shape["tg"])),
                         "output_bytes": shape["output_bytes"], "spread": spread(reps), "reps": len(reps),
                         "intercept": None if b else a["intercept"], "tag": "control",
                         "off": None if b else a["off"], "off_k": None if b else a["off_k"]})
    got = intervals(series)
    for row in rows:
        row["us"] = got.get((row["shape"], row["what"]))
    brief = [dict({k: next((r["us"] for r in rows if (r["shape"], r["what"]) == (name, what)), None) for k, what in BRIEF.items()},
                  shape=name, grid="×".join(map(str, shape["grid"])), tg="×".join(map(str, shape["tg"])), tag="control")
             for name, shape in shapes.items()]
    tables = [table("µs per boundary", [
        ("shape", "Shape", str), ("grid", "Grid", str), ("tg", "Group", str), ("dispatch", "dispatch", est), ("barrier", "+ barrier", est),
        ("encoder", "+ encoder split instead", est), ("buffer", "+ buffer split instead", est),
        ("payload", "one more dependent dispatch, payload fixed", est)], brief,
        "Splits: on top of a dispatch behind a barrier. The last column cuts a fixed read into one more dependent piece.")]
    notes = ["One Mac, no weights. µs per step of a K-ladder (least squares over all K, per repetition)."]
    if full:
        notes.append("“Off the line” is the largest distance of a K's mean from the fit: large against the slope, the cost is "
                     "not linear in K and the slope is only an average.")
        tables.append(table("Per step", [
            ("shape", "Shape", str), ("grid", "Grid", str), ("tg", "Group", str), ("what", "One more …", str),
            ("us", "µs", lambda e: est(e, 3)), ("spread", "p10 – p90 over repetitions", lambda s: f"{s[0]:.3f} – {s[1]:.3f}"),
            ("intercept", "fixed µs per eval", num), ("off", "off the line µs", num), ("off_k", "at K", str)], rows))
    return dict(report="boundary", title="Cost of one dispatch boundary", run=str(path), notes=notes,
                tables=tables + [table("Fingerprint", FINGER, prints)])


FINGER = [("what", "Case", str), ("us", "median µs", num), ("spread", "p10 – p90", lambda s: f"{s[0]:.2f} – {s[1]:.2f}")]


def spread(xs):
    return [quantile(xs, 0.1), quantile(xs, 0.9)]


# --- ops --------------------------------------------------------------------------------------------------------------

RELAUNCHED = ("relaunch-2", "relaunch-1", "relaunch-32x1024-4x4")
CHAINS = {"iso": "probe", "hot": "probe", "stub-chain": "probe", **{f"iso-{name}": "probe" for name in RELAUNCHED},
          "roof": "control", "roof-best": "control", "loads": "control", "incache": "control", "given": "control", "selector-given": "control"}
ADDED = {"ins-empty": "add a barriered empty dispatch", "ins-enc": "add an encoder split",
         "ins-commit": "add a commit"}
PER = [("us0", "rank 0 µs each", lambda e: est(e)), ("us1", "rank 1 µs each", lambda e: est(e)),
       ("ms0", "rank 0 ms per pass", lambda e: est(e, 3)), ("ms1", "rank 1 ms per pass", lambda e: est(e, 3))]


def differences(run, wanted, by="wall"):
    """wanted: rows with `terms` [(coefficient, arm)] and `count`; adds µs per occurrence and ms per pass, per rank."""
    got = intervals({(i, r): run.combine(r, row["terms"], by) for i, row in enumerate(wanted) for r in (0, 1)})
    for i, row in enumerate(wanted):
        del row["terms"]
        for r in (0, 1):
            e = dict(got[i, r], absolute=row["tag"] == "direct")
            row[f"us{r}"], row[f"ms{r}"] = scaled(e, 1 / row["count"]), scaled(e, 1e-3)
    return wanted


def closure(run, title, full, whole, parts, names):
    """full = whole + Σ (full − part) + ε, by wall time and by GPU-busy time."""
    lines = [("T(full)", [(1, full)], "direct"), (f"T({names[0]})", [(1, whole)], "direct"),
             (f"Σ (full − {names[1]}) over {len(parts)} arms", [(len(parts), full)] + [(-1, a) for a in parts], "probe"),
             (f"residual ε = full − {names[0].split(',')[0]} − Σ", [(1 - len(parts), full), (-1, whole)] + [(1, a) for a in parts], "probe")]
    rows = [{"what": what, "tag": tag} for what, _, tag in lines]
    for by in run.series:
        for row, got in zip(rows, differences(run, [{"count": 1, "terms": t, "tag": tag} for _, t, tag in lines], by)):
            row.update({f"{by}{r}": got[f"ms{r}"] for r in (0, 1)})
    return table(title, [("what", "", str)] + [(f"{by}{r}", f"rank {r} {name} ms", lambda e: est(e, 3))
                                               for by, name in (("wall", "wall"), ("busy", "GPU busy")) if by in run.series for r in (0, 1)], rows,
                 "ε is signed and stays unassigned: positive, work that only shows when several operators go at once (they "
                 "overlap); negative, savings counted more than once, or, in wall time, a stubbed block that waits for the host."
                 + (" An arm whose GPU work is short waits for the host in wall time; GPU busy leaves that out. It is the union of "
                    "the buffers' spans in the traced rounds, waits inside a buffer included." if "busy" in run.series else ""))


def ops_pass(run, pass_):
    full = run.one(pass_, "full")
    census = [x for x in run.census if x["pass"] == pass_]
    if not full:
        raise ValueError(f"{run.path}: {pass_} has no full arm to compare with")
    count = lambda a: run.arms[a]["occurrences"]
    tables = []

    # The block itself: the untouched block, the A/A noise, and everything stubbed.
    rows = [{"what": "full (armed tap, nothing replaced)", "count": 1, "terms": [(1, full)], "tag": "direct"}]
    for name, what in (("null", "null − full: the tap disarmed"), ("repeat", "repeat − full: A/A"),
                       ("allstub", "allstub − full: a copy stub for every tapped dispatch")):
        if run.one(pass_, name):
            rows.append({"what": what, "count": 1, "terms": [(1, run.one(pass_, name)), (-1, full)], "tag": "probe"})
    tables.append(table(f"{pass_}: the block", [("what", "", str)] + PER[2:], differences(run, rows)))

    # C: work in place.
    loo, groups = run.find(pass_, "loo"), run.find(pass_, "group-loo")
    rows = [{"key": a[2], "count": count(a), "terms": [(1, full), (-1, a)], "tag": "probe"} for a in loo]
    for a in groups:
        natives = next((x["native_members"] for x in census if a[2] in x["native"]), [])
        members = ", ".join(f"{n} ×{c}" if c > 1 else n for n, c in Counter(natives).items())
        rows.append({"key": a[2], "count": count(a), "terms": [(1, full), (-1, a)], "members": members, "tag": "probe"})
    rows = sorted(differences(run, rows), key=lambda x: -x["ms0"]["mean"])
    tables.append(table(f"{pass_}: work in place (C)", [("key", "Operator", str), ("count", "per pass", str)] + PER
                        + [("members", "native primitives", str)], rows,
                        "full − leave-one-out: the block's wall time saved when a copy stub with the same bindings and "
                        "outputs replaces the operator everywhere. The stub's own copy is not taken off, and work hidden "
                        "behind a concurrent dispatch does not show."))

    # The skeleton: weight kernels that read a single K step keep their launch, bindings and outputs' shapes.
    rows = []
    for a in run.find(pass_, "skeleton"):
        rows.append({"what": "full − skeleton: reading and multiplying", "key": a[2], "count": count(a),
                     "terms": [(1, full), (-1, a)], "tag": "probe"})
        stub, zero = ((pass_, name) + a[2:] for name in ("loo", "skeleton-zero"))
        for other, what in ((zero, "skeleton − skeleton-zero: the first K step's reads"), (stub, "skeleton − copy stub: the rest")):
            if other in run.arms:
                rows.append({"what": what, "key": a[2], "count": count(a), "terms": [(1, a), (-1, other)], "tag": "probe"})
        if zero in run.arms and stub in run.arms:
            rows.append({"what": "skeleton-zero − copy stub: the launch", "key": a[2], "count": count(a),
                         "terms": [(1, zero), (-1, stub)], "tag": "probe"})
    tables.append(table(f"{pass_}: weight kernels reduced to one K step or none", [("key", "Operator", str), ("what", "Part", str),
                        ("count", "per pass", str)] + PER, differences(run, rows),
                        "skeleton: every lane reads its first weights, then copies the outputs at the operator's own launch. "
                        "skeleton-zero: the same copy without reading a weight."))

    rows = [{"key": a[2], "launch": name.removeprefix("relaunch-"), "count": count(a), "terms": [(1, full), (-1, a)], "tag": "probe"}
            for name in RELAUNCHED for a in run.find(pass_, name)]
    tables.append(table(f"{pass_}: relaunched in place", [("key", "Operator", str), ("launch", "Launch", str),
                        ("count", "per pass", str)] + PER, differences(run, rows),
                        "full − the block with the operator at another launch: positive is a gain. Same arithmetic, same bytes. 2 and 1: "
                        "that many matrix rows per SIMD group (4 in production), with as many times more threads per threadgroup. "
                        "32x1024-4x4: 32 threadgroups of 1,024 threads, 16 rows per SIMD group in four loops of 4."))

    # Named sets of operators and native groups, each replaced as one.
    member = lambda m: re.fullmatch(r"(?:(\d+):)?(.*)", m).groups()  # KEY, or LAYER:KEY for one layer only
    sets = {a: [member(m) for m in run.arms[a]["members"]] for a in run.find(pass_, "loo-set")}
    rows = [{"key": a[2], "tapped": sum(not k.startswith("native:") for _, k in s), "natives": sum(k.startswith("native:") for _, k in s),
             "members": run.arms[a]["members"], "count": count(a), "terms": [(1, full), (-1, a)], "tag": "probe"} for a, s in sets.items()]
    shared = [f"{a[2]} and {b[2]}" for a, b in combinations(sets, 2)
              if any(k == other and (None in (l, m) or l == m) for l, k in sets[a] for m, other in sets[b])]
    tables.append(table(f"{pass_}: sets replaced together (C)", [("key", "Set", str), ("tapped", "operators", str), ("natives", "native groups", str)]
                        + PER[2:], sorted(differences(run, rows), key=lambda x: -x["ms0"]["mean"]),
                        "full − the block with copy stubs for the whole set."
                        + (f" Sets that share members, not to be added: {'; '.join(shared)}." if shared else "")))

    # D: boundaries in place.
    rows = []
    for a in run.find(pass_, "separate"):
        merged = (pass_, "merge") + a[2:]
        if merged not in run.arms:
            raise ValueError(f"{run.path}: {a[2]} has no merge arm")
        rows.append({"key": a[2], "count": count(a), "terms": [(1, a), (-1, merged)], "tag": "probe"})
    rows.sort(key=lambda x: -x["count"])
    signatures = defaultdict(tuple)
    for x in census:
        if x["kernel"] != "native":
            signatures[x["layer"]] += (x["kernel"],)
    if rows and signatures:
        common = Counter(signatures.values()).most_common(1)[0][0]
        ordinary = {layer for layer, s in signatures.items() if s == common}
        pool = [a for a in run.find(pass_, "separate") if a[2].count("+") == 1 and ordinary <= set(a[3])]
        if len(pool) > 1:
            rows.insert(0, {"key": f"**all {len(pool)} edges below that every ordinary layer has, summed**", "count": sum(map(count, pool)),
                            "terms": [t for a in pool for t in ((1, a), (-1, (pass_, "merge") + a[2:]))], "tag": "probe"})
    tables.append(table(f"{pass_}: boundaries removed in place (D)", [("key", "Edge", str), ("count", "edges per pass", str)] + PER,
                        differences(run, rows),
                        "Merge: two copy stubs − one stub writing the same outputs. What the dispatch boundary costs with the "
                        "copied outputs held equal. The sum adds edges that were removed one kind at a time; µs each is its mean."))
    rows = differences(run, [{"key": a[2], "arm": name, "count": count(a), "terms": [(1, a), (-1, full)], "tag": "probe"}
                             for name in ADDED for a in run.find(pass_, name)])
    places = {}
    for row in rows:
        place = places.setdefault((row["key"], row["count"]), {"key": row["key"], "count": row["count"], "tag": "probe"})
        place.update({f"{row['arm']}{r}": row[f"us{r}"] for r in (0, 1)})
    tables.append(table(f"{pass_}: boundaries added in place (D)", [("key", "After", str), ("count", "places per pass", str)]
                        + [(f"{name}{r}", f"{what}, rank {r} µs", est) for name, what in ADDED.items() for r in (0, 1)
                           if any(f"{name}{r}" in p for p in places.values())],
                        sorted(places.values(), key=lambda x: -x["count"]), "One boundary more at each place − full, µs each."))

    # The sums: real − unit = exchange, unit − copy stub = local staging and add.
    rows = []
    for unit in run.find(pass_, "sum-unit"):
        stub = (pass_, "loo") + unit[2:]
        parts = [("exchange delay (real − unit)", full, unit)]
        if stub in run.arms:
            parts += [("local work (unit − copy stub)", unit, stub), ("whole sum (real − copy stub)", full, stub)]
        rows += [{"what": what, "key": unit[2], "count": count(unit), "terms": [(1, a), (-1, b)], "tag": "probe"}
                 for what, a, b in parts]
    tables.append(table(f"{pass_}: TP sums (E)", [("what", "Part", str), ("key", "Sum", str), ("count", "count", str)] + PER,
                        differences(run, rows), "The unit arm adds a preloaded peer partial with the same geometry and no wait."))

    # Chains and controls: raw time per occurrence, then what the pairs differ by.
    chains = {name: {a[2]: a for a in run.find(pass_, name)} for name in CHAINS}
    rows = []
    for key in sorted({k for c in chains.values() for k in c}):
        for name, tag in CHAINS.items():
            a = chains[name].get(key)
            if not a:
                continue
            us = [run.mean(r, a) / count(a) for r in (0, 1)]
            size = run.arms[a]["bytes"] and run.arms[a]["bytes"] / count(a)
            rows.append({"key": key, "arm": name, "count": count(a),
                         "us0": us[0], "us1": us[1], "bytes": size, "gbs": size and size / us[0] / 1e3, "tag": tag})
    tables.append(table(f"{pass_}: alone, and the controls", [
        ("key", "Operator", str), ("arm", "Arm", str), ("count", "in the chain", str), ("us0", "rank 0 µs each", num),
        ("us1", "rank 1 µs each", num), ("bytes", "logical bytes each", lambda x: f"{x:.0f}"),
        ("gbs", "rank 0 logical GB/s", num)], rows,
        "Whole chain time over its length, launch and final wait included. iso: the operator over its layers' real "
        "inputs; hot: one layer's inputs each time; iso-relaunch-…: iso at that launch; "
        "roof: a plain read of the same bytes at the same launch size, roof-best at the fastest one for that many bytes."))
    rows = []
    for key, iso in chains["iso"].items():
        for name in ("hot", "stub-chain", *(f"iso-{n}" for n in RELAUNCHED), "roof", "roof-best", "loads", "incache", "given", "selector-given"):
            other = chains[name].get(key)
            if other and count(other) == count(iso):
                rows.append({"key": key, "what": f"iso − {name}", "count": count(iso), "terms": [(1, iso), (-1, other)],
                             "tag": "probe" if CHAINS[name] == "probe" else "control"})
    tables.append(table(f"{pass_}: alone against its controls", [("key", "Operator", str), ("what", "Difference", str),
                        ("count", "in the chain", str)] + PER[:2], differences(run, rows),
                        "iso, iso-relaunch-… and hot carry one copy stub of the first input per step to order the chain; the controls do not."))

    # F: does the sum of the savings explain the block?
    calls = Counter((x["key"], x["layer"]) for x in census if x["kernel"] != "native")
    covered = Counter((a[2], layer) for a in loo for layer in a[3])
    stub = run.one(pass_, "allstub")
    if stub and calls and covered == calls and sum(map(count, loo)) == sum(calls.values()):
        tables.append(closure(run, f"{pass_}: closure (F)", full, stub, loo,
                              (f"allstub, {sum(calls.values())} stubs and the native primitives", "loo")))
    elif loo:
        tables.append(table(f"{pass_}: closure (F)", [("what", "", str)], [{
            "what": f"not formed: allstub {'present' if stub else 'missing'}, leave-one-out covers "
                    f"{sum((covered & calls).values())} of {sum(calls.values())} dispatches"
                    + (f", {sum((covered - calls).values())} more than once" if covered - calls else ""), "tag": "probe"}]))
    skeletons = {a[2]: a for a in run.find(pass_, "skeleton")}
    whole = skeletons.pop("all", None)
    if whole and sum(map(count, skeletons.values())) == count(whole):
        tables.append(closure(run, f"{pass_}: closure of the skeletons", full, whole, list(skeletons.values()),
                              (f"skeleton of all, {count(whole)} weight kernels", "skeleton")))

    if run.gpu:
        rows = []
        for a in run.windows[0]:
            if a[0] != pass_ or a[1] == "fingerprint":
                continue
            row = {"arm": a[1], "key": a[2], "rounds": len(run.gpu[0][a]), "tag": "direct"}
            for r in (0, 1):
                row[f"wall{r}"] = run.mean(r, a) / 1e3 if a in run.wall[r] else None
                row.update({f"{k}{r}": statistics.fmean(x[k] for x in run.gpu[r][a].values()) / 1e3 for k in ("busy", "idle", "lead")})
            rows.append(row)
        ms = lambda x: num(x, 3)
        tables.append(table(f"{pass_}: GPU busy in the traced rounds", [("arm", "Arm", str), ("key", "Operator", str), ("rounds", "traced rounds", str)]
                            + [(f"{k}{r}", f"rank {r} {name} ms", ms) for k, name in (
                                ("wall", "wall" + (", traced" if run.traced else ", untraced")), ("busy", "GPU busy"), ("idle", "idle between buffers"),
                                ("lead", "before the first")) for r in (0, 1)], rows,
                            "Means. Busy is the union of the command buffers' spans in the arm's window: it holds waits inside a "
                            "buffer (TP sums, fences) and work drained after the packet. Idle between buffers is the GPU waiting for the host."))
        if pass_ == "verify":
            samples = []
            for name, a in (("full", full), ("skeleton", whole), ("skeleton-zero", (pass_, "skeleton-zero") + whole[2:] if whole else None)):
                if a in run.windows[0]:
                    samples.append((name, [layers_in(run, r, run.windows[r][a].values()) for r in (0, 1)]))
            tables.append(layer_table("verify: GPU time by layer", samples))
    return tables


# 1214's layers by what they do besides the common attention and MoE.
LAYERS = [("window only", (0,)), ("window only, Engram", (1,)), ("ratio-2 keys and index source", (2, 8)),
          ("ratio-2 keys and index source, Engram", (14,)), ("ratio-1 keys and index source", (20,)), ("first candidate selection", (24,)),
          ("candidate selection", (28, 32, 36))]
LAYERS.append(("ordinary", tuple(sorted(set(range(40)) - {n for _, ns in LAYERS for n in ns}))))


# The last kernel of the buffer a layer is cut at. The verify commits after every layer's hc_post. Plain decode runs on into
# the next layer there and commits, as the verify does too, after the routed up projection.
CUTS = {"own end": ("hc_post",), "MoE up": ("moe_up", "moe_rows_up")}


def layer_times(dispatches, spans, cut="own end"):
    """[(ns, ns of it with the GPU idle)] of the 40 layers of one verify, between the ends of the buffers that a layer's
    `cut` kernel ends. Layer 0 starts at the first buffer. None when some layer's buffer does not end there."""
    last = {e["id"]: e["op"] for e in dispatches}
    ends = [e["id"] for e in dispatches if any(k in e["op"] for k in CUTS[cut])][:40]
    if len(set(ends)) < 40 or not all(i in spans and any(k in last[i] for k in CUTS[cut]) for i in ends):
        return None
    mine = [spans[i] for i in dict.fromkeys(e["id"] for e in dispatches) if i in spans]
    at, out = mine[0][0], []
    for i in ends:
        end = spans[i][1]
        out.append((end - at, end - at - covered(mine, at, end)))
        at = end
    return out


def layers_in(run, rank, windows, cut="own end"):
    rows = run.dispatches[rank]
    times = [e["start_ns"] for e in rows]
    got = [layer_times(rows[bisect_left(times, a):bisect_left(times, b)], run.spans[rank], cut) for a, b in windows]
    return [x for x in got if x]


def ordinary_layers(run):
    """The ordinary layers of every traced arm that runs the trunk, at both cuts, and against the arm it replaces."""
    layers = dict(LAYERS)["ordinary"]
    of = lambda got, k: statistics.fmean(got[n][k] for n in layers) / 1e3
    arms = {}  # {arm: {cut: per rank {traced round: [layer_times]}}}
    for a in run.windows[0]:
        if a[0] != "verify" or a[1] in CHAINS or a[1] == "fingerprint":
            continue
        cuts = {}
        for cut in CUTS:
            ranks = [{n: got[0] for n, w in run.windows[r][a].items() if (got := layers_in(run, r, [w], cut))} for r in (0, 1)]
            if all(len(got) == len(run.windows[r][a]) for r, got in enumerate(ranks)):
                cuts[cut] = ranks
        if cuts:
            arms[a] = cuts
    full = run.one("verify", "full")
    folds = {a[2]: a for a in arms if a[1] == "fold"}
    rows, series = [], {}
    for a, cuts in arms.items():
        row = {"arm": a[1], "key": a[2], "rounds": len(run.windows[0][a]), "tag": "direct"}
        base = folds.get("verify") if a[1] == "fold" else full
        shared = [c for c in CUTS if base in arms and a != base and c in cuts and c in arms[base]]
        for r in (0, 1):
            for cut, ranks in cuts.items():
                row[f"{cut}{r}"] = [statistics.fmean(of(x, k) for x in ranks[r].values()) for k in (0, 1)]
            if shared:
                mine, other = cuts[shared[0]][r], arms[base][shared[0]][r]
                series[len(rows), r] = {b: statistics.fmean(of(mine[n], 0) - of(other[n], 0) for n in (b, c))
                                        for b, c in run.pairs(set(mine) & set(other))}
        rows.append(row)
    for (i, r), e in intervals(series).items():
        rows[i][f"d{r}"] = e
    return table("Ordinary layers of every traced arm", [("arm", "Arm", str), ("key", "Operator", str), ("rounds", "traced rounds", str)] + [
        c for r in (0, 1) for c in [(f"{cut}{r}", f"rank {r} cut at {cut}, µs (idle)", lambda x: f"{x[0]:.1f} ({x[1]:.1f})") for cut in CUTS]
        + [(f"d{r}", f"rank {r} − reference, µs", lambda e: est(e, 1))]], rows,
        f"µs per layer, means over the {len(layers)} ordinary layers of layer table's types. Cut at its own end: from one layer's "
        "last buffer to the next one's. Cut at the MoE up: between the ends of the buffers that the routed up projection "
        "ends, so a layer brings the tail (down, sum, residual) of the one before it. Plain decode has no commit at the end of a layer "
        "and only the second cut fits it. The reference is the full arm, for the plain fold the verify fold, at the first cut that both have. "
        "In brackets: the GPU was idle. Traced.")


# --- experiments on the time in which memory idles --------------------------------------------------------------------

def ordinary_time(run, rank, arm):
    """{traced round: µs of one ordinary layer}"""
    out, layers = {}, dict(LAYERS)["ordinary"]
    for n, window in run.windows[rank][arm].items():
        got = layers_in(run, rank, [window])
        if not got:
            raise ValueError(f"{run.path}: rank {rank}, {arm[1]} {arm[2]}, round {n}: a layer does not end a buffer with hc_post")
        out[n] = statistics.fmean(got[0][i][0] for i in layers) / 1e3
    return out


def experiments(run):
    """The look-ahead, lean and relaunched arms of a traced verify against the full block: one table."""
    full = run.one("verify", "full")
    arms = [a for a in run.windows[0] if a[0] == "verify" and (a[1].startswith("touch-") or a[1] == "lean" or a[1] in RELAUNCHED)]
    if not full or not arms:
        return []
    pairs = [(f"{a[1]} − full" + (": A/A" if a[1] == "repeat" else ""), a, full) for a in run.find("verify", "repeat") + arms]
    pairs += [(what, a, other) for name, what in (("touch-other", "touch-next − touch-other: the lines"), ("touch-none", "touch-next − touch-none: the reads"))
              for a in arms if a[1] == "touch-next" and (other := ("verify", name) + a[2:]) in arms]
    rows = [{"what": what, "key": a[2], "tag": "probe"} for what, a, _ in pairs]
    used = {x for _, a, b in pairs for x in (a, b)}
    metrics = {"layer": (1, [{a: ordinary_time(run, r, a) for a in used} for r in (0, 1)]),
               "busy": (1e-3, [{a: {n: x["busy"] for n, x in run.gpu[r][a].items()} for a in used} for r in (0, 1)]),
               "wall": (1e-3, [{a: run.wall[r][a] for a in used} for r in (0, 1)])}
    for name, (unit, ranks) in metrics.items():
        series = {(i, r): {b: unit * statistics.fmean(ranks[r][a][n] - ranks[r][ref][n] for n in (b, c))
                           for b, c in run.pairs(set(ranks[r][a]) & set(ranks[r][ref]))}
                  for i, (_, a, ref) in enumerate(pairs) for r in (0, 1)}
        for (i, r), e in intervals(series).items():
            rows[i][f"{name}{r}"] = e
    base = [statistics.fmean(metrics["layer"][1][r][full].values()) for r in (0, 1)]
    own = [a for a in arms if a[1].startswith("touch-") and "@in:" not in a[2]]
    return [table("Experiments: one ordinary layer, GPU busy and wall time", [("what", "Difference", str), ("key", "", str)] + [
        (f"{name}{r}", f"{what}, rank {r}", lambda e, d=digits: est(e, d)) for name, what, digits in (
            ("layer", "ordinary layer µs", 2), ("busy", "GPU busy ms", 3), ("wall", "wall ms", 3)) for r in (0, 1)], rows,
        f"Negative is faster. An ordinary layer of the full block takes {base[0]:.1f} / {base[1]:.1f} µs of GPU time (rank 0 / 1), from the end "
        "of one layer's hc_post buffer to the next one's. Layer and busy times: traced rounds; wall time: untraced ones. touch-next: a "
        "word per line of the weights named, read ahead; touch-other: of another layer's; touch-none: the dispatch without a read. "
        "KEY+N: behind KEY for the layer N after its own, in a command buffer of its own; in:KEY+N: beside KEY, within the block's. lean: the mixes without the "
        "work that only their coefficients need, so what remains of it beside other work is not counted; deep: also without the attention's partial sums "
        "and mixed row; fold: with the mixed row and its norm made inside the fold behind them.")] + (
        [overlaps(run, full, own, {pairs[i][1]: r for i, r in enumerate(rows) if pairs[i][2] == full})] if own else [])


def overlaps(run, full, arms, differences):
    """Whether the block went on beside the touches in command buffers of their own, and the arms' differences where it did."""
    ordinary, rows, series = dict(LAYERS)["ordinary"], [], {}
    for a in arms:
        place = a[2].split("@")[1]
        ahead = 1 if place == "ahead" else int(place.rsplit("+", 1)[1])
        row = {"arm": a[1], "key": a[2], "tag": "direct"}
        for r in (0, 1):
            times = [e["start_ns"] for e in run.dispatches[r]]
            beside_, taken = defaultdict(list), {}
            for n, (x, y) in run.windows[r][a].items():
                mine = run.dispatches[r][bisect_left(times, x):bisect_left(times, y)]
                touch = {e["id"] for e in mine if "leo_probe_touch" in e["op"]}
                per = Counter(e["id"] for e in mine)
                if len(touch) != 40 - ahead or any(per[i] > 1 for i in touch):
                    raise ValueError(f"{run.path}: rank {r}, {a[1]} {a[2]}: not one touch per layer, each in a command buffer of its own")
                order = list(per)
                after = [(i, next((j for j in order[k + 1:] if j not in touch), None)) for k, i in enumerate(order) if i in touch]
                for layer, (i, j) in enumerate(after):
                    beside_[layer + ahead].append(j is not None and run.spans[r][j][0] < run.spans[r][i][1])
                taken[n] = [[z[0] / 1e3 for z in layers_in(run, r, [w])[0]] for w in ((x, y), run.windows[r][full][n])]
            share = {l: statistics.fmean(beside_[l]) for l in ordinary if l in beside_}
            some = [l for l, s in share.items() if s > 0.5]
            row.update({f"layers{r}": share, f"share{r}": len(some) / len(share), f"alone{r}": [l for l in share if l not in some], f"all{r}": differences[a][f"layer{r}"]})
            if some:
                gain = {n: statistics.fmean(x[l] - y[l] for l in some) for n, (x, y) in taken.items()}
                series[len(rows), r] = {b: statistics.fmean(gain[n] for n in (b, c)) for b, c in run.pairs(set(gain))}
        rows.append(row)
    for (i, r), e in intervals(series).items():
        rows[i][f"some{r}"] = e
    return table("Touches beside the block", [("arm", "Arm", str), ("key", "", str)] + [c for r in (0, 1) for c in (
        (f"share{r}", f"layers with overlap, rank {r}", lambda x: f"{x:.0%}"), (f"alone{r}", "layers without", lambda v: ", ".join(map(str, v)) or "none"),
        (f"all{r}", "− full, all ordinary layers, µs", est), (f"some{r}", "only those with overlap, µs", est))], rows,
        "Overlap: the block's next command buffer began before the touch ended, in more than half of the traced rounds; without it the GPU ran "
        "them one after the other. By the ordinary layer that the touch was for. The last column picks layers by what happened in them: a diagnostic.")


def layer_table(title, samples, cut="own end"):
    """samples: [(label, per rank [layer_times])]; empty when no verify could be cut into layers."""
    samples = [(label, ranks) for label, ranks in samples if all(ranks)]
    rows = []
    for name, layers in LAYERS + [("**all, summed**", tuple(range(40)))]:
        each = 1 if name.startswith("**") else len(layers)
        row = {"type": name, "layers": ", ".join(map(str, layers)) if len(layers) < 5 else f"{len(layers)} layers", "tag": "direct"}
        for label, ranks in samples:
            for r, got in enumerate(ranks):
                row[f"{label}{r}"] = [statistics.fmean(sum(x[n][k] for n in layers) for x in got) / each / 1e3 for k in (0, 1)]
        rows.append(row)
    return table(title, [("type", "Layer type", str), ("layers", "Layers", str)] + [
        (f"{label}{r}", f"{label}, rank {r} µs (idle)", lambda x: f"{x[0]:.1f} ({x[1]:.1f})") for label, ranks in samples for r in range(len(ranks))],
        rows if samples else [], "µs per layer, means over " + "; ".join(
            f"{' / '.join(str(len(g)) for g in ranks)} {label} verifies" for label, ranks in samples) + ". " + ("A layer runs from the end of the "
        "previous layer's last buffer to the end of its own" if cut == "own end" else "A layer runs from the end of the previous layer's "
        "routed up projection to the end of its own, so with the previous layer's tail, and the last one's is left out") +
        "; layer 0 from the first buffer, so with the ids and the embedding. In brackets: the GPU was idle, waiting for the host. Traced.")


def cycle_closure(run):
    """The live cycles of the snapshot's class against its verify and draft passes run alone."""
    s = run.snapshot
    arms = [run.one(p, "full") for p in ("verify", "draft")]
    rows = []
    for r in (0, 1):
        blocks = defaultdict(list)
        for x in run.cycles[r]:
            if x["since_switch"] > 0 and all(x[k] == s[k] for k in ("depth", "rows", "draft_rows")):
                blocks[x["block"]].append(x["ms"])
        if not blocks or not all(arms):
            continue
        live = [statistics.fmean(v) for v in blocks.values()]
        verify, draft = (run.mean(r, a) / 1e3 for a in arms)
        n = len(live)
        rows.append({"rank": r, "live": statistics.fmean(live), "sd": statistics.stdev(live) / math.sqrt(n) if n > 1 else None,
                     "cycles": sum(map(len, blocks.values())), "blocks": n, "verify": verify, "draft": draft,
                     "rest": statistics.fmean(live) - verify - draft, "tag": "inference"})
    return table("The live cycle against its passes (F)", [
        ("rank", "Rank", str), ("live", "live cycle ms", lambda x: num(x, 3)), ("sd", "standard error", lambda x: num(x, 3)),
        ("cycles", "cycles", str), ("blocks", "in blocks", str), ("verify", "verify alone ms", lambda x: num(x, 3)),
        ("draft", "draft alone ms", lambda x: num(x, 3)), ("rest", "rest ms (signed)", lambda x: num(x, 3))], rows,
        "Live cycles of the snapshot's class in the same process. They have other contents than the snapshot, so the rest "
        "is not a paired difference: host work and waits less what the live cycle overlaps.")


def fingerprints(run):
    rows = []
    for a in run.find("verify", "fingerprint") or run.find("draft", "fingerprint"):
        for r in (0, 1):
            xs = list(run.wall[r][a].values())
            rows.append({"what": f"{a[2]}, rank {r}", "us": statistics.median(xs), "spread": spread(xs), "tag": "control"})
    return table("Fingerprint", FINGER, rows, "For comparing launches; never a correction.")


def ops(run):
    run = Run(run, gpu=True)
    passes = [p for p in ("verify", "draft") if run.find(p, "full")]
    folds = {a[2]: a for a in run.find("verify", "fold")}
    if not passes and set(folds) != {"verify", "plain"}:
        raise ValueError(f"{run.path}: no full arm")
    tables = [t for p in passes for t in ops_pass(run, p)]
    if set(folds) == {"verify", "plain"}:
        rows = [{"what": f"{k} trunk, R = 1", "count": 1, "terms": [(1, folds[k])], "tag": "direct"} for k in ("verify", "plain")]
        rows.append({"what": "verify − plain", "count": 1, "terms": [(1, folds["verify"]), (-1, folds["plain"])], "tag": "probe"})
        tables.append(table("The verify trunk against plain decode's fused one", [("what", "", str)] + PER[2:], differences(run, rows),
                            "The same single row through both, up to the hidden state before the head. The verify's final norm is one "
                            "dispatch, plain decode's MLX's chain, so the difference is smaller than what the fused trunk saves: by "
                            "43 us in a two-row verify on 2026-12-24, not measured at one row."))
    if run.gpu:
        if set(folds) == {"verify", "plain"} and folds["plain"] in run.windows[0]:
            tables.append(layer_table("The folds: GPU time by layer", [
                (k, [layers_in(run, r, run.windows[r][folds[k]].values(), "MoE up") for r in (0, 1)]) for k in ("verify", "plain")], "MoE up"))
        tables.append(ordinary_layers(run))
        tables += experiments(run)
    tables += [cycle_closure(run), fingerprints(run)]
    notes = run.notes()
    if run.unsupported:
        notes.append("Not run (unsupported): " + ", ".join(f"{x['pass']} {x['arm']} {x['key']}" for x in run.unsupported) + ".")
    return dict(report="ops", title="Decode operators in place", run=run.path, snapshot=run.snapshot, notes=notes, tables=tables)


def brief_name(pipeline):
    """A pipeline's name without MLX's prefix and its template arguments."""
    return re.sub(r"(_\d+_[A-Z].*|_bm\d+_.*|_hgs_\d+.*|_axpby\d.*|(?<=probe_simd|.probe_nax)_.*)", "", pipeline.replace("custom_kernel_", ""))


# --- ceilings ---------------------------------------------------------------------------------------------------------

def rate(slopes, amount):
    """amount per µs / 1000 (GB/s, GFLOP/s) at the median of the rounds' µs per call, with the quartiles' rates. It is
    clear when the 95 % order-statistic interval of the median time stays above zero; `floor` is the rate at that
    interval's upper end."""
    xs, n = sorted(slopes), len(slopes)
    k = tail = 0
    while (tail := tail + math.comb(n, k) / 2 ** n) <= 0.025:
        k += 1
    at = lambda us: amount / us / 1e3 if us > 0 else math.inf
    return dict(value=at(statistics.median(xs)), low=at(quantile(xs, 0.75)), high=at(quantile(xs, 0.25)),
                us=statistics.median(xs), n=n, clear=k > 0 and xs[k - 1] > 0, floor=at(xs[n - k]) if k else 0.0)


def rated(e, quartiles=True):
    if not e["clear"]:
        return "?" if e["floor"] in (0, math.inf) else f"> {num(e['floor'], 0)}"
    return num(e["value"], 0) + (f" [{num(e['low'], 0)} – {num(e['high'], 0)}]" if quartiles else "")


def ceilings(path, full=False):
    ranks, each = both_ranks(path, "ceilings"), (0, 1)
    groups = [defaultdict(list) for _ in ranks]
    fields = {"read": ("class", "grid", "threads", "path_geometry", "logical_bytes"), "ladder": ("logical_bytes",),
              "multiply": ("k", "n", "kind", "pipeline", "r", "logical_flops"), "chase": ("bytes",), "fingerprint": ()}
    for d, rows in zip(groups, ranks):
        for x in rows:
            d[x["case"], tuple(tuple(x[f]) if isinstance(x[f], list) else x[f] for f in fields[x["case"]])].append(x)

    def rates(case, key, field, amount):
        got = [[x[field]["us_per_call"] for x in groups[r][case, key] if x[field]] for r in each]
        return {f"{field}{r}": rate(got[r], amount) for r in each if got[r]}

    def cols(field, header, fmt=rated):
        return [(f"{field}{r}", f"rank {r} {header}", fmt) for r in each]

    of = lambda case: [key for c, key in groups[0] if c == case]
    reads = []
    for key in of("read"):
        name, grid, threads, own, size = key
        reads.append(dict(rates("read", key, "rotating", size), **rates("read", key, "repeated", size), tag="logical", own=own,
                          **{"class": name}, launch="×".join(map(str, grid)) + f" / {threads}", mb=size / 1e6))
    brief = []
    for name in dict.fromkeys(row["class"] for row in reads):
        mine = [row for row in reads if row["class"] == name]
        field = "rotating" if "rotating0" in mine[0] else "repeated"
        # The least time over both ranks among the launches whose time is clear of zero.
        sure = [row for row in mine if all(row[f"{field}{r}"]["clear"] for r in each)]
        best = min(sure, key=lambda row: sum(row[f"{field}{r}"]["us"] for r in each)) if sure else None
        brief += [dict(row, role=" and ".join(w for w, ok in (("own", row["own"]), ("best", row is best)) if ok))
                  for row in mine if row["own"] or row is best]
    launch = [("launch", "grid / threads per group", str), ("mb", "MB", num)]
    speeds = cols("rotating", "GB/s, rotating layers") + cols("repeated", "GB/s, same bytes again")
    tables = [table("Reads, logical GB/s", [("class", "Weights", str), ("role", "Launch", str), *launch, *speeds], brief,
                    "own: the operator's launch shape; best: the fastest launch tried whose time is clear of zero, picked from "
                    "these data and so optimistic. Rotating walks four layers' weights; the same bytes again can come from the cache.")]
    if full:
        tables.append(table("Reads: every launch", [("class", "Weights", str), *launch, *speeds], reads))
        tables.append(table("Read size ladder, logical GB/s", [("mb", "MB", lambda x: num(x, 3)), *cols("read", "")],
                            [dict(rates("ladder", k, "read", k[0]), mb=k[0] / 1e6, tag="logical") for k in of("ladder")], "The calls of a point are independent and may overlap."))
    rows = {}
    for key in of("multiply"):
        k, n, kind, pipeline, r_, flops = key
        got = rates("multiply", key, "timing", flops)
        row = rows.setdefault((k, n, kind), {"k": k, "n": n, "kind": kind, "pipelines": {}, "tag": "logical"})
        name = " + ".join(re.sub(r"_bfloat16(_t_gs_32_b_4)?|_nc0|_probe", "", brief_name(p)) for p in pipeline)
        row["pipelines"].setdefault(name, []).append(r_)
        row[f"R{r_}"] = [got[f"timing{r}"] for r in each]
    rows = sorted(rows.values(), key=lambda x: (x["k"], x["kind"]))
    tables.append(table("Multiply, logical GFLOP/s", [("k", "K", str), ("n", "N", str), ("kind", "Kind", str)]
                        + [(f"R{r}", f"R = {r}", lambda es: " / ".join(rated(e, False) for e in es))
                           for r in sorted({k[4] for k in of("multiply")})]
                        + [("pipelines", "Pipeline that ran (at R)",
                            lambda x: "; ".join(f"{p} ({', '.join(map(str, rs))})" for p, rs in x.items()))], rows,
                        "rank 0 / rank 1. 2·R·K·N operations; padding is not counted. The calls of a "
                        "point are independent and may overlap."))
    rows = []
    for key in of("chase"):
        row = {"span": f"{key[0] / 1024:.0f} KiB" if key[0] < 1 << 30 else f"{key[0] / (1 << 30):.0f} GiB", "tag": "control"}
        for r in each:
            rounds = defaultdict(dict)
            for x in groups[r]["chase", key]:
                rounds[x["round"]][x["hops"]] = x["eval_us"]
            for name, hops in (("all", sorted(next(iter(rounds.values())))), ("last", sorted(next(iter(rounds.values())))[-2:])):
                xs = [fit(hops, [v[h] for h in hops])[0] * 1e3 for v in rounds.values()]
                row[f"{name}{r}"] = [statistics.median(xs), quantile(xs, 0.25), quantile(xs, 0.75)]
        rows.append(row)
    ns = lambda x: f"{x[0]:.0f} [{x[1]:.0f} – {x[2]:.0f}]"
    tables.append(table("Dependent loads, ns each", [("span", "Span", str), *cols("all", "all hop counts", ns), *cols("last", "last two only", ns)], rows,
                        "Slope of the time over the hops, per round. The two slopes agree when the time is linear in the hops."))
    rows = [{"what": f"64 MiB read, rank {r}", "us": statistics.median(us), "spread": spread(us), "tag": "control"}
            for r in each for us in [[x["eval_us"] for x in groups[r]["fingerprint", ()]]] if us]
    tables.append(table("Fingerprint", FINGER, rows))
    return dict(report="ceilings", title="Read, multiply and latency ceilings", run=str(path), notes=[
        "Rates come from the µs per call: the slope over n, 2n and 4n calls (n per case) in one eval, so launch and wait are out. Median of "
        "the rounds [quartiles].", "“> x”: the median time is not clear of zero at 95 %, so there is no rate, only the least "
        "one that interval allows; “?”: not even that."], tables=tables)


# --- lagged chains ----------------------------------------------------------------------------------------------------

def chain_layers(dispatches, spans):
    """(chains, [[(start, end) of the layer, its buffers' spans] per layer] per chain) of one pass. A layer ends a buffer with its
    hc_post; the chains' layers were submitted in turn. None when the ends do not fit."""
    last = {e["id"]: e["op"] for e in dispatches}
    order = list(dict.fromkeys(e["id"] for e in dispatches))
    ends = [i for i in order if "hc_post" in last[i]]
    n = len(ends) // 40
    if n not in (1, 2) or len(ends) != 40 * n or not all(i in spans for i in ends):
        return None
    layers, mine = [], []
    for i in order:
        if i in spans:
            mine.append(spans[i])
        if "hc_post" in last[i]:
            layers.append(((min(a for a, _ in mine), spans[i][1]), mine))
            mine = []
    return n, [layers[c::n] for c in range(n)]


def beside(a, b):
    """How much of the spans `b` runs while one of `a` does."""
    x, y = min(p for p, _ in a + b), max(q for _, q in a + b)
    return (covered(a, x, y) + covered(b, x, y) - covered(a + b, x, y)) / covered(b, x, y)


def lagged(path):
    """`probe lagged`: two one-row chains against the two-row verify trunk."""
    found = [r for r in (0, 1) if (Path(path) / f"rank{r}" / "probe-lagged.jsonl").exists()]
    if len(found) != 1:
        raise ValueError(f"{path}: expected one rank's probe-lagged.jsonl")
    rank, = found
    rows = jsonl(Path(path) / f"rank{rank}" / "probe-lagged.jsonl")
    if [x["kind"] for x in rows].count("setup") != 1 or rows[-1]["kind"] != "end":
        raise ValueError(f"{path}: expected one complete run")
    setup, experts = rows[0], {x["arm"]: x["experts"] for x in rows if x["kind"] == "arm"}
    timed = {(x["arm"], x["trace"]): x for x in rows if x["kind"] == "time"}
    arms = list(experts)
    if any((a, t) not in timed for a in arms for t in (0, 1)):
        raise ValueError(f"{path}: an arm has no untraced or no traced rounds")
    events = native(path, rank, {"gpu_command_buffer", "gpu_dispatch"})
    spans = {e["id"]: (e["start_ns"], e["end_ns"]) for e in events if e["name"] == "gpu_command_buffer" and e["end_ns"] > e["start_ns"]}
    dispatches = [e for e in events if e["name"] == "gpu_dispatch"]
    times = [e["start_ns"] for e in dispatches]
    ordinary = dict(LAYERS)["ordinary"]
    series = {k: {a: {} for a in arms} for k in ("layer", "busy", "wall")}
    pairs, sums, first = defaultdict(lambda: defaultdict(list)), {}, 10 ** 30
    for a in arms:
        series["wall"][a] = {n: us / 1e3 for n, us in zip(timed[a, 0]["round"], timed[a, 0]["wall_us"])}
        for n, (x, y) in zip(timed[a, 1]["round"], timed[a, 1]["window_ns"]):
            mine = dispatches[bisect_left(times, x):bisect_left(times, y)]
            got = chain_layers(mine, spans)
            if not got or got[0] != (2 if a.startswith("two") else 1):
                raise ValueError(f"{path}: {a}, round {n}: its layers do not end buffers with hc_post, in turn")
            chains = got[1]
            ends = [max(c[l][0][1] for c in chains) for l in range(40)]
            series["layer"][a][n] = statistics.fmean(ends[l] - ends[l - 1] for l in ordinary) / 1e3
            all_ = [s for i in dict.fromkeys(e["id"] for e in mine) if (s := spans.get(i))]
            series["busy"][a][n] = covered(all_, min(p for p, _ in all_), max(q for _, q in all_)) / 1e6
            sums[a] = (sum("leo_fkp_" in e["op"] for e in mine), sum("leo_fkc_" in e["op"] for e in mine), sum(e["op"].startswith("tpc_") for e in mine))
            if len(chains) == 2:
                for l in ordinary:
                    (s0, e0), b0 = chains[0][l]
                    (s1, e1), b1 = chains[1][l]
                    pairs[a]["start"].append((s1 - s0) / 1e3)
                    pairs[a]["end"].append((e1 - e0) / 1e3)
                pairs[a]["share"].append(beside([s for x in chains[0] for s in x[1]], [s for x in chains[1] for s in x[1]]))
    blocks = lambda v: {b: statistics.fmean(v[n] for n in (b, c)) for b, c in Run.pairs(set(v))}
    mean = lambda k, a: statistics.fmean(series[k][a].values())
    out = [{"arm": a, "experts": experts[a], "sums": "{} + {} fused, {} separate".format(*sums[a]), "tag": "probe",
            **{k: mean(k, a) for k in series}} for a in arms]
    for base in ("merged", "merged-sums"):
        for k in ("layer", "busy"):
            ref = blocks(series[k][base])
            diff = {a: {b: v - ref[b] for b, v in blocks(series[k][a]).items() if b in ref} for a in arms if a != base}
            for a, e in intervals(diff).items():
                next(r for r in out if r["arm"] == a)[f"{k}/{base}"] = [1 + e["mean"] / mean(k, base), e["half"] / mean(k, base)]
    by = {r["arm"]: r for r in out}
    ratio = lambda v: f"{v[0]:.3f} ± {v[1]:.3f}"
    same = by["two-same"]
    notes = [f"**two-same takes {same['layer']:.1f} µs per ordinary layer for both chains: {ratio(same['layer/merged'])} of merged, "
              f"{ratio(same['layer/merged-sums'])} of merged-sums.**",
              f"One Mac, rank {rank}'s weights, Identity: the activations and routes are not the served ones. Position {setup['pos']}; {rows[-1]['completed']} of "
              f"{setup['planned']} rounds; {len(Run.pairs(set(series['layer']['merged'])))} traced blocks of two mirrored rounds."]
    show = lambda v: f"{v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]"
    lag = [{"arm": a, "tag": "direct", **{k: [quantile(v[k], q) for q in (0.5, 0.1, 0.9)] for k in ("start", "end")}, "share": statistics.fmean(v["share"])}
           for a, v in pairs.items()]
    return dict(report="lagged", title="Two lagged one-row chains against one two-row pass", run=str(path), notes=notes, tables=[
        table("Per pass", [("arm", "Arm", str), ("layer", "ordinary layer µs", num), ("layer/merged", "over merged", ratio),
                           ("layer/merged-sums", "over merged-sums", ratio), ("busy", "GPU busy ms", lambda x: num(x, 3)), ("busy/merged", "over merged", ratio),
                           ("busy/merged-sums", "over merged-sums", ratio), ("wall", "wall ms, untraced", lambda x: num(x, 3)), ("sums", "TP sum dispatches", str),
                           ("experts", "distinct experts per layer", num)], out,
              "GPU time in the traced rounds; an ordinary layer ends with the later chain's hc_post. one: the first token alone. two-same: both tokens, "
              "neither chain waits for the other. two-serial: every layer waits for "
              "the other chain's, through a copy. two-other: chain 1 reads the projections, gate and experts of other layers. merged: the two-row verify trunk; "
              "repeat: again. With Identity merged runs no sum, while a chain's fused kernels stage their rows and add a peer's of -0.0 (producers + consumers); "
              "merged-sums does so in separate dispatches, as two Macs do, without the wait. The chains are built before their wall time starts, merged is not."),
        table("The chains beside each other", [("arm", "Arm", str), ("start", "chain 1's layer starts later by, µs", show), ("end", "and ends later by, µs", show),
                                               ("share", "share of chain 1's time beside chain 0", lambda x: f"{x:.0%}")], lag,
              "Ordinary layers, medians [10 %, 90 %], from the spans of the command buffers: a buffer that waits for another one's result can have begun already, so "
              "the ends are the safer number.")])


def retention(path):
    """`probe retention`: what a first read saves the second, by how much is read in between."""
    rows = jsonl(path)
    if len({x["event"] for x in rows}) != 1 or sum(x["case"] == "end" for x in rows) != 1:
        raise ValueError(f"{path}: expected one complete retention run")
    rounds = rows[-1]["rounds"]
    pairs = Run.pairs(set(range(rounds)))
    if not pairs:
        raise ValueError(f"{path}: no complete pair of rounds")
    block = lambda us: {b: statistics.fmean(us[n] for n in (b, c)) for b, c in pairs}
    chains = defaultdict(dict)
    for x in rows:
        if x["case"] == "chain":
            chains[x["what"]][x["calls"]] = x
    each, size = {}, {}
    for what, by in chains.items():
        short, long = sorted(by)
        a, b = block(by[short]["wall_us"]), block(by[long]["wall_us"])
        each[what] = {n: (b[n] - a[n]) / (long - short) for n in a}
        size[what] = by[long]["bytes"]
    link = statistics.fmean(each["link"].values())
    cold = {t: statistics.fmean(each[t].values()) - n * link for t, n in (("wq_b", 1), ("all", 2))}
    series, control = {}, {}
    for x in rows:
        if x["case"] == "pair" and not x["reuse"]:
            control[x["first"], x["target"], x["filler_mb"]] = block(x["wall_us"])
    for x in rows:
        if x["case"] == "pair" and x["reuse"]:
            key = x["first"], x["target"], x["filler_mb"]
            series[key] = {n: (control[key][n] - us) / x["calls"] for n, us in block(x["wall_us"]).items()}
    got = intervals(series)
    tables = []
    firsts = list(dict.fromkeys(k[0] for k in series))
    for target in ("wq_b", "all"):
        out = []
        for mb in sorted({k[2] for k in series}):
            row = {"mb": mb, "tag": "probe"}
            for first in firsts:
                key = first, target, mb
                row[first] = got[key]
                row[f"{first} share"] = got[key]["mean"] / cold[target]
            out.append(row)
        tables.append(table(f"What the first read saves the second: {target}, {size[target] / 1e6:.1f} MB", [("mb", "MB read in between", str)] + [
            c for first in firsts for c in ((first, f"first {first}, µs", lambda e: est(e, 1)), (f"{first} share", "of the cold read", lambda x: f"{x:.0%}"))], out,
            f"The same first read of other weights − of the weights read next. The cold read takes {cold[target]:.1f} µs. read: production's kernels; "
            "touch-N: a word every N bytes."))
    spans = intervals(each)
    out = []
    for what in chains:
        us = spans[what]["mean"]
        out.append({"what": what, "us": dict(spans[what], absolute=True), "bytes": size[what], "gbs": size[what] / us / 1e3 if size[what] else None,
                    "tag": "direct"})
    tables.append(table("One step alone", [("what", "Step", str), ("us", "µs", lambda e: est(e, 2)), ("bytes", "bytes of the weights", str), ("gbs", "GB/s of them", num)], out,
                        "From chains of two lengths, over rotating weights. wq_b, all: production's kernels with the copies that link them. "
                        "touch-GxT-N: G threadgroups of T threads, a word every N bytes of all three weights."))
    notes = [f"{len(pairs)} blocks of two mirrored rounds."]
    return dict(report="retention", title="Retention of weights that were read once", run=str(path), notes=notes, tables=tables)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("limits")
    p.add_argument("run")
    p = sub.add_parser("boundary")
    p.add_argument("path", metavar="FILE")
    p = sub.add_parser("ops")
    p.add_argument("run")
    p = sub.add_parser("retention")
    p.add_argument("path", metavar="FILE")
    p = sub.add_parser("lagged")
    p.add_argument("path", metavar="RUN_DIR")
    p = sub.add_parser("ceilings")
    p.add_argument("path", metavar="RUN_DIR")
    for cmd in ("boundary", "ceilings"):
        sub.choices[cmd].add_argument("--full", action="store_true", help="also the long tables")
    for p in sub.choices.values():
        p.add_argument("--json", action="store_true")
    a = vars(ap.parse_args())
    cmd, as_json = a.pop("cmd"), a.pop("json")
    rep = {"limits": limits, "boundary": boundary, "ops": ops, "retention": retention, "lagged": lagged, "ceilings": ceilings}[cmd](**a)
    print(json.dumps(plain(rep), ensure_ascii=False) if as_json else markdown(rep), end="\n" if as_json else "")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as e:
        sys.exit(f"decode-ops-report: {type(e).__name__ + ': ' if isinstance(e, KeyError) else ''}{e}")
