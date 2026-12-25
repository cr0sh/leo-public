#!/usr/bin/env python3
"""Tables of `probe batch-ops` (docs/ops.md, "Decode operator profile"), from one launch at a time.

  tools/batch-ops-report.py ops RUN_DIR --cpu HOST_A HOST_B   # the launch gate; work in place, sets, rows, kernels, boundaries, controls, sums, experts
  tools/batch-ops-report.py static RUN_DIR                    # every dispatch of each layer type and stage, from the census

Everything is a difference between arms of one process and one snapshot, over the traced rounds: in GPU-busy time, and in wall
time beside it. Untraced rounds are not read. The rules, tags and intervals are tools/decode-ops-report.py's.
"""
import argparse
import importlib.util
import json
import math
import os
import re
import statistics
import sys
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime
from itertools import groupby
from pathlib import Path


def tool(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ops = tool("decode-ops-report")
est, fit, intervals, num, spread, table = ops.est, ops.fit, ops.intervals, ops.num, ops.spread, ops.table


CONTROLS = ("roof", "roof-once", "loads", "incache", "hollow")
# Isolated arms: calls, each linked to the one before by a copy; copies alone; the grouped MoE on subsets of the rows, and its links alone.
LINKED = ("iso", "iso-variant", "moe-up", "moe-down")
COPIES = ("iso-links", "stub-chain", "stub-tiny")
MOE = ("moe-up", "moe-down", "moe-link")
# A window this far from its arm's median is flagged: the larger of FLOOR µs and WIDTH scaled median deviations.
FLOOR, WIDTH = 1000.0, 8 * 1.4826
MOST_FLAGS = 2  # on one rank: with more in one arm, its contrasts stay unresolved
# The union of the closure sets, and it with an empty dispatch for every copy besides: {key of the arm: how it reads}.
UNION = ("loo-set", "union")
TWICE = {"before": "before its copy, which waits for it", "beside": "beside its copy"}
# Two operators as one copy stub each, as one stub, and as one stub with a tiny dispatch beside it, so that there are as many dispatches as in the first.
FORMS = ("separate", "merge", "merge-pad")
TRUNKS = ("verify", "step")  # the passes through the forty layers


def spikes(values):
    """{round: (value, median, limit)} of the windows of one arm, status and rank that stand apart."""
    if not values:
        return {}
    mid = statistics.median(values.values())
    limit = max(FLOOR, WIDTH * statistics.median(abs(v - mid) for v in values.values()))
    return {n: (v, mid, limit) for n, v in values.items() if abs(v - mid) > limit}


class Batch(ops.Run):
    """One batch-ops launch. A block is (pass, cut), its rows and widths in `blocks`; an arm is (block, arm, key)."""

    ENCODING = frozenset({"gpu_event_signal", "gpu_commit_reason"})
    def __init__(self, path):
        self.path, self.ranks = str(path), ops.both_ranks(path, "batch-ops")
        rows = self.ranks[0]
        self.snapshot, self.end = ops.snapshot_and_end(path, rows)
        self.unsupported = [x for x in rows if x["kind"] == "unsupported"]
        of = lambda x: (x["pass"], x["cut"])
        self.blocks, self.by_block = {}, {k: defaultdict(list) for k in ("census", "routes", "closure", "moe_subset")}
        for x in rows:
            if x["kind"] in self.by_block:
                self.by_block[x["kind"]][of(x)].append(x)
                self.blocks.setdefault(of(x), x)
        self.arms, self.windows, wall = {}, ({}, {}), ({}, {})
        for r, rows in enumerate(self.ranks):
            for x in rows:
                if x["kind"] != "time" or x["arm"] == "cycle" or not x["trace"]:
                    continue
                arm = (of(x), x["arm"], x["key"])
                if arm in wall[r]:
                    raise ValueError(f"{path}: arm {arm} is recorded twice")
                wall[r][arm] = dict(zip(x["round"], x["wall_us"]))
                self.windows[r][arm] = dict(zip(x["round"], x["window_ns"]))
                self.arms[arm] = x
        self.ran, self.counts, self.times = ({}, {}), ({}, {}), None
        self.gpu = self.gpu_times()
        if not self.gpu:
            raise ValueError(f"{path}: no traced round")
        self.broken = self.refuse_broken()
        self.series = {"busy": tuple({a: {n: x["busy"] for n, x in v.items()} for a, v in gpu.items()} for gpu in self.gpu), "wall": wall}
        self.flags, self.drops = {}, []
        for r in (0, 1):
            for arm, values in self.series["busy"][r].items():
                self.flags.update({(arm, r, n): dict(zip(("value", "median", "limit"), x)) for n, x in spikes(values).items()})
        for i, k in enumerate(sorted(self.flags, key=lambda k: (str(k[0]), k[2], k[1]))):
            self.flags[k]["id"] = f"F{i + 1}"

    def dispatched(self, a, b):
        """Rank 0's dispatches encoded in [a, b)."""
        if self.times is None:
            self.times = [e["start_ns"] for e in self.dispatches[0]]
        return self.dispatches[0][bisect_left(self.times, a):bisect_left(self.times, b)]
    def encoded(self, arm):
        """Rank 0's windows of an arm whose dispatches are held: its first two traced rounds."""
        return [w for _, w in sorted(self.windows[0].get(arm, {}).items())[:2]]

    def keep(self, rank):
        """All command buffers, but only the dispatches that a table reads, as a trace has tens of millions: the reference
        arms' (time by layer), and what was encoded of two more arms."""
        full = [w for a, v in self.windows[rank].items() if a[1] in ("full", "repeat") for w in v.values()]
        more = [w for a in self.windows[0] if a[1] in ("natives", "twice") or a[1:] == UNION for w in self.encoded(a)]
        more += [w for a in self.windows[0] if a[1] in FORMS for w in self.encoded(a)[:1]]
        held = sorted(map(tuple, full + (more if rank == 0 else [])))
        alone = sorted((*w, a, n) for a, v in self.windows[rank].items() if a[1] in LINKED + COPIES + CONTROLS + MOE for n, w in v.items())
        counted = sorted((*w, a, n) for a, v in self.windows[rank].items() if a[1] == "twice" or a[1:] == UNION for n, w in v.items())
        kernels = set()
        def keep(e):
            if e["name"] != "gpu_dispatch":
                return True
            at = e["start_ns"]
            i = bisect_left(alone, (at + 1,)) - 1
            if i >= 0 and at < alone[i][1]:
                self.ran[rank].setdefault(alone[i][2:], Counter())[e["kernel"]] += 1
            i = bisect_left(counted, (at + 1,)) - 1
            if i >= 0 and at < counted[i][1]:
                self.counts[rank].setdefault(counted[i][2:], Counter()).update({e["kernel"]: 1, "barriers": e["aux"], ("buffer", e["id"]): 1})
            i = bisect_left(held, (at + 1,)) - 1
            new = e["kernel"] not in kernels  # one of each, for its name
            kernels.add(e["kernel"])
            return new or i >= 0 and at < held[i][1]
        return keep

    def refuse_broken(self):
        """{isolated arm: why} of those that did not dispatch their whole chain in every traced window, on either rank; they are taken out."""
        broken = {}
        for r in (0, 1):
            copies = {e["kernel"] for e in self.dispatches[r] if "probe_copy" in e["op"]}
            for arm in [a for a in self.windows[r] if a[1] in LINKED + COPIES + CONTROLS + MOE]:
                calls = self.arms[arm]["occurrences"]
                for n in self.windows[r][arm]:
                    ran = self.ran[r].get((arm, n), Counter())
                    links = sum(c for k, c in ran.items() if k in copies)
                    work = sum(ran.values()) - links
                    if arm[1] in LINKED:
                        ok, want = links == calls - 1 and work >= calls and work % calls == 0, f"{calls} calls and {calls - 1} links"
                    elif arm[1] == "moe-link":  # its first call has nothing to wait for, like that of the chain it stands for
                        ok, want = links == calls - 1 and not work, f"{calls - 1} links"
                    elif arm[1] in COPIES:
                        ok, want = links == calls and not work, f"{calls} copies"
                    else:
                        ok, want = links + work >= calls, f"at least {calls} dispatches"
                    if not ok:
                        broken.setdefault(arm, f"{work} dispatches and {links} copies in round {n} on rank {r}, not {want}")
        for arm in broken:
            del self.arms[arm]
        return broken

    def reference(self, block):
        """The untouched block: the mean of its interleaved full arms."""
        full = [a for a in self.arms if a[0] == block and a[1] in ("full", "repeat")]
        return [(1 / len(full), a) for a in full]

    def units(self, rank, terms, by):
        """{pair of rounds: Σ coefficient × µs} over the pairs in which all the terms' arms ran."""
        values = self.series[by][rank]
        if not terms or any(a not in values for _, a in terms):
            return {}
        shared = set.intersection(*(set(values[a]) for _, a in terms))
        return {b[0]: sum(c * values[a][n] for c, a in terms for n in b) / 2 for b in self.pairs(shared)}

    def flagged(self, arms):
        """The flags of a contrast's arms on either rank."""
        return {k: x for k, x in self.flags.items() if k[0] in arms}

    def screened(self, items, by, title):
        """{key: (its row's name, {pair of rounds: value}, its arms)} -> {key: interval} over the pairs in which neither rank flags a
        window of any of the arms; `all`: over all pairs, where that is another number. `drops` keeps the account."""
        items = {k: v for k, v in items.items() if v[1]}
        lost = {}
        for k, (_, units, arms) in items.items():
            flags = self.flagged(set(arms))
            lost[k] = flags, {n - n % 2 for *_, n in flags} & set(units)
        every = intervals({k: v[1] for k, v in items.items()})
        clean = intervals({k: {n: x for n, x in v[1].items() if n not in lost[k][1]} for k, v in items.items()})
        for k, (name, units, _) in items.items():
            flags, pairs = lost[k]
            if not pairs:
                continue
            kept, most = len(units) - len(pairs), max(Counter(f[:2] for f in flags).values())
            e = clean[k] = dict(clean.get(k) or dict(every[k], mean=math.nan), all=every[k], kept=kept, dropped=sorted(pairs))
            if most > MOST_FLAGS:
                e["refused"] = f"{most} windows of an arm flagged"
            elif kept < ops.MIN_BLOCKS <= len(units):
                e["refused"] = f"{kept} pairs left"
            if "refused" in e:
                e["resolved"] = False
            ids = sorted((x["id"] for (*_, n), x in flags.items() if n - n % 2 in pairs), key=lambda i: int(i[1:]))
            self.drops.append({"table": title, "row": name, "by": by, "flags": ", ".join(ids),
                               "kept": kept, "pairs": ", ".join(f"{n}/{n + 1}" for n in sorted(pairs)), "clean": e, "all": e["all"], "tag": "probe"})
        return clean

    def found(self, block, *names):
        return [a for a in self.arms if a[0] == block and a[1] in names]

    def label(self, block):
        x = self.blocks[block]
        if block[0] == "step":
            return f"step {x['n']}" + (f", {self.kernels(block)}" if self.kernels(block) != RULE else "")
        widths = "-".join(map(str, x["widths"]))
        return f"{block[0]} {x['n']} ({widths})" + (f", {x['draft_rows']} draft rows" if block[0] == "draft" else "")

    def kernels(self, block):
        """The kernels a block runs: production's rule, or a forced one."""
        return self.blocks[block].get("kernels") or RULE

    def alike(self):
        """{(pass, rows, widths, depths): {kernels: block}}: the blocks that differ in their kernels only."""
        out = defaultdict(dict)
        for block, x in self.blocks.items():
            out[block[0], x["n"], tuple(x["widths"]), tuple(x["depths"])][self.kernels(block)] = block
        return out

    def notes(self):
        s, e, plain = self.snapshot, self.end, any(b[0] == "step" for b in self.blocks)
        done = {self.label(b): x["completing"] for b, x in self.blocks.items() if x.get("completing") is not None}
        what = "; streams whose compressor completes a row in this step: " + ", ".join(f"{n} in {b}" for b, n in done.items()) if done else ""
        out = [f"Run `{Path(self.path).name}`: set {s['set']}, {len(s['cases'])} streams at positions {min(s['pos'])} – {max(s['pos'])}, "
               + (f"plain step {s['cycle']}{what}." if plain else f"call {s['cycle']}; uncapped verify rows {s['uncapped']}, next depths {s['next_depth']}."),
               f"{e['completed']} of {e['planned']} planned rounds. All blocks are cut from this one snapshot: the spread between rounds says nothing about other calls.",
               "**These are traced rounds: wall times are not production's.**"]
        for block, rows in self.by_block["closure"].items():
            for x in rows:
                if x["outside"] or x["twice"]:
                    out.append(f"**{self.label(block)}: the closure sets miss {x['outside']} and share {x['twice']}.**")
        idle = [statistics.median(x["idle"] for a, v in gpu.items() if a[1] in ("full", "repeat") for x in v.values()) for gpu in self.gpu]
        out.append(f"Inside the full blocks the GPU was idle for {idle[0]:.0f} µs on rank 0 and {idle[1]:.0f} on rank 1 (medians). A rank whose host falls behind "
                   "idles, and the other's GPU waits for it in the sums, which counts as busy: then no time of this launch is the operators'.")
        if self.flags:
            out.append(f"{len(self.flags)} windows stand apart and are flagged. Estimates leave out their pairs of rounds; [all pairs: …] stands beside one that this "
                       "changes. The last two tables list both.")
        if self.broken:
            out.append("**Refused, their chains did not run in full**: " + "; ".join(f"{self.label(a[0])} {a[1]} {a[2]} ({why})" for a, why in self.broken.items()) + ".")
        if self.unsupported:
            out.append("Not run: " + ", ".join(f"{x['pass']} {x['cut']} {x['arm']} {x['key']} ({x['reason']})" for x in self.unsupported) + ".")
        return out


RULE = "rule"

# The gate that a launch passes before its effects are read: median GPU idle in the untouched blocks (µs), pairs of rounds without a flagged
# reference, one reference's mean against all four's (a share, or µs if that is more), and other processes' CPU (cores, median). Other work slows
# alternating arms of one process alike, so their differences bear more of it than a level does.
IDLE, PAIRS, APART, FOREIGN, ALTERNATING = 1000.0, 6, (0.01, 250.0), 3.0, 4.0


def foreign_cpu(path, own, start, end, count):
    """Cores that others than the processes `own` and the sampler used, per sample of `top -l N -s 1 -o cpu -stats pid,command,cpu` between two
    times, in seconds since the epoch, on a Mac of `count` cores. The dates are taken as this Mac's local time."""
    out = []
    for text in Path(path).read_text(encoding="utf-8", errors="replace").split("Processes: ")[2:]:  # the first sample has no interval
        date, idle = re.search(r"^(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)", text, re.M), re.search(r"([\d.]+)% idle", text)
        if not date or not idle or not start <= datetime.strptime(date[1], "%Y/%m/%d %H:%M:%S").timestamp() <= end:
            continue
        mine = sum(float(cpu) for pid, name, cpu in re.findall(r"^\s*(\d+)\S?\s+(.+?)\s+([\d.]+)\s*$", text.partition("%CPU")[2], re.M) if int(pid) in own or name == "top")
        out.append((100 - float(idle[1])) / 100 * count - mine / 100)
    return out


def timed_rounds(run, rank):
    """When the timed rounds started and ended, in seconds since the epoch: a rank writes its first log line as its trace starts."""
    folder = Path(run.path) / f"rank{rank}"
    with open(folder / "native-timeline.jsonl", encoding="utf-8") as f:
        began = json.loads(f.readline())["start_ns"]
    stamp = re.search(r"\d{4}-\d\d-\d\dT[\d:.]+Z", (folder / "log").read_text(encoding="utf-8"))
    wall = datetime.fromisoformat(stamp[0].replace("Z", "+00:00")).timestamp()
    windows = [w for x in run.ranks[rank] if x["kind"] == "time" for w in x["window_ns"]]
    return [wall + (ns - began) / 1e9 for ns in (min(a for a, _ in windows), max(b for _, b in windows))]


def cpu_limit(run):
    """How many cores others may take, and why: more where every block has arms to set against its untouched ones, or the same block on other kernels."""
    changed = {a[0] for a in run.arms if a[1] not in ("full", "repeat", "fingerprint")}
    changed |= {block for blocks in run.alike().values() if len(blocks) > 1 for block in blocks.values()}
    return (ALTERNATING, "arms alternate in one process") if changed >= set(run.blocks) else (FOREIGN, "levels")


def gate(run, cpu, cores=None, core_count=None):
    """Every check of the launch, in order. What cannot be checked counts against it. `cores`: a CPU limit in place of today's."""
    rows = []
    def check(what, value, limit, ok, block=None, rank=None):
        rows.append({"what": what, "block": block and run.label(block), "rank": rank, "value": value, "limit": limit, "ok": "yes" if ok else "**no**", "tag": "direct"})
    for block in run.blocks:
        refs = [a for _, a in run.reference(block)]
        if len(refs) != 4:
            check("untouched arms", len(refs), "4", False, block)
            continue
        for r, gpu in enumerate(run.gpu):
            idle = statistics.median(x["idle"] for a in refs for x in gpu[a].values())
            check("GPU idle in the untouched blocks, median µs", idle, f"≤ {IDLE:.0f}", idle <= IDLE, block, r)
        flagged = {n - n % 2 for *_, n in run.flagged(set(refs))}
        shared = set.intersection(*(set(v[a]) for v in run.series["busy"] for a in refs))
        pairs = [p for p in run.pairs(shared) if p[0] not in flagged]
        check("pairs of rounds without a flagged reference", len(pairs), f"≥ {PAIRS}", len(pairs) >= PAIRS, block)
        for r in (0, 1) if pairs else ():
            means = [statistics.fmean(run.series["busy"][r][a][n] for p in pairs for n in p) for a in refs]
            common = statistics.fmean(means)
            far, limit = max(abs(m - common) for m in means), max(APART[0] * common, APART[1])
            check("A/A: one reference's mean from all four's, µs", far, f"≤ {limit:.0f}", far <= limit, block, r)
    launcher = json.loads((Path(run.path) / "status.json").read_text()) if cpu else {}
    most, why = cpu_limit(run) if cores is None else (cores, "as given")
    for r in (0, 1):
        what = "other processes' CPU in the timed rounds, median cores"
        if not cpu:
            check(what, None, "no samples given", False, rank=r)
            continue
        own = {launcher["launcher_pid"], *(x["pid"] for x in launcher["ranks"] if x["rank"] == r)}
        got = foreign_cpu(cpu[r], own, *timed_rounds(run, r), core_count or os.cpu_count())
        took = statistics.median(got) if got else None
        check(f"{what} ({len(got)} samples)", took, f"≤ {most:g} ({why})", bool(got) and took <= most, rank=r)
        rows[-1]["busy"] = bool(got) and took > FOREIGN
    return rows


def shown(e, digits=2):
    """An estimate without the flagged pairs; the one over all pairs beside it where they differ."""
    if not e or "all" not in e:
        return est(e, digits)
    mine = "—" if math.isnan(e["mean"]) else est(e, digits).removesuffix(" unresolved") + ("" if e["resolved"] or math.isinf(e["half"]) else " unresolved")
    return mine + (f" ({e['refused']})" if "refused" in e else "") + f" [all pairs: {est(e['all'], digits)}]"


def deltas(run, rows, title):
    """rows with `terms`; adds {by}{rank}: µs per pass, with one simultaneous interval per table and kind of time."""
    for by in run.series:
        name = lambda row: ", ".join(str(row[k]) for k in ("block", "key", "n", "kind", "name", "what") if row.get(k) is not None)
        got = run.screened({(i, r): (f"{name(row)}, rank {r}", run.units(r, row["terms"], by), [a for _, a in row["terms"]])
                            for i, row in enumerate(rows) for r in (0, 1)}, by, title)
        for (i, r), e in got.items():
            rows[i][f"{by}{r}"] = dict(e, absolute=rows[i]["tag"] == "direct")
    for row in rows:
        del row["terms"]
    return rows


def by_time(digits=1):
    return [(f"{by}{r}", f"rank {r} {name} µs", lambda e: shown(e, digits)) for by, name in (("busy", "GPU busy"), ("wall", "wall, traced")) for r in (0, 1)]


def rank_0(row):
    """The mean GPU-busy time on rank 0; None where flags left nothing."""
    e = row.get("busy0")
    return e["mean"] if e and not math.isnan(e["mean"]) else None


def operators(run, block):
    """{operator: its kernels, calls and layers} in graph order."""
    out = {}
    for x in run.by_block["census"][block]:
        if x["kernel"] != "native":
            o = out.setdefault(x["op"], {"kernels": Counter(), "layers": set()})
            o["kernels"][x["kernel"]] += 1
            o["layers"].add(x["layer"])
    return out


def batch_blocks(run):
    rows = []
    for block in run.blocks:
        ref = run.reference(block)
        if not ref:
            continue
        minus = lambda arms: [(1, a) for a in arms] + [(-c, a) for c, a in ref]
        what = [("the block", ref, "direct")]
        what += [(f"A/A: one full arm − the mean of {len(ref)}", minus([a]), "probe") for _, a in ref if len(ref) > 1]
        for arm, name in (("natives", "natives: every working group of MLX primitives as one copy"), ("allstub", "allstub: every tapped call as a copy")):
            what += [(f"{name}, − the block", minus([a]), "probe") for a in run.found(block, arm)]
        rows += [{"block": run.label(block), "what": w, "terms": t, "tag": tag} for w, t, tag in what]
    return table("Blocks", [("block", "Block", str), ("what", "", str), *by_time()], deltas(run, rows, "Blocks"),
                 "µs per pass. The reference of every difference below is the mean of a block's interleaved full arms.")


def batch_work(run, block):
    ref, calls, rows = run.reference(block), operators(run, block), []
    for a in run.found(block, "loo", "group-loo"):
        x = run.arms[a]
        kernels = calls.get(a[2], {}).get("kernels", {a[2].split("#")[0]: x["occurrences"]} if a[1] == "loo" else {})
        rows.append({"key": a[2], "kernels": ", ".join(f"{k} ×{n}" for k, n in kernels.items()), "count": x["occurrences"], "layers": len(x["layers"]),
                     "copied": x["copied_bytes"] / 1e6, "terms": ref + [(-1, a)], "tag": "probe"})
    deltas(run, rows, f"{run.label(block)}: work in place")
    rows.sort(key=lambda x: -(rank_0(x) or 0))
    return table(f"{run.label(block)}: work in place", [
        ("key", "Operator", str), ("kernels", "Kernels", str), ("count", "calls", str), ("layers", "layers", str), ("copied", "MB its stubs copy", num),
        *by_time()], rows, "The block − the block with a copy stub for every call of the operator: exposed work over a copy. "
        "The copy is not added back; `alone` gives its cost per byte.")


def batch_closure(run):
    rows = []
    for block in run.blocks:
        ref, sets = run.reference(block), run.found(block, "loo-set")
        union = [a for a in sets if a[2] == "union"]
        sets = [a for a in sets if a[2] != "union"]
        at = lambda what, terms: {"block": run.label(block), "what": what, "terms": terms, "tag": "probe"}
        rows += [dict(at(a[2], ref + [(-1, a)]), copied=run.arms[a]["copied_bytes"] / 1e6) for a in sets]
        if union and run.by_block["closure"][block]:
            names = run.by_block["closure"][block][0]["sets"]
            parts = [a for a in sets if a[2] in names]
            rows.append(dict(at("union of the closure sets", ref + [(-1, union[0])]), copied=run.arms[union[0]]["copied_bytes"] / 1e6))
            if len(parts) == len(names):
                rows.append(at("**E = block − union − Σ (block − set)**", [(c * (1 - len(parts)), a) for c, a in ref]
                               + [(-1, union[0])] + [(1, a) for a in parts]))
    return table("Sets, and closure", [("block", "Block", str), ("what", "Set", str), ("copied", "MB its stubs copy", num), *by_time()], deltas(run, rows, "Sets, and closure"),
                 "The block − the block with the whole set stubbed. E is signed and stays unassigned; read it in GPU-busy time: positive, work that "
                 "shows only when several sets go at once; negative, savings counted twice.")


def batch_twice(run):
    """What one more dispatch costs: the union of the closure sets with an empty dispatch for every copy, against the union."""
    rows, title = [], "What a dispatch costs"
    kinds = [{e["kernel"]: k for e in run.dispatches[r] for k in ("probe_copy", "probe_empty") if k in e["op"]} for r in (0, 1)]
    def window(r, arm, n):
        """(copies, empty dispatches, others), barriers and command buffers of one window."""
        got, ran = Counter(), run.counts[r].get((arm, n), Counter())
        for k, c in ran.items():
            got["barriers" if k == "barriers" else "buffers" if isinstance(k, tuple) else kinds[r].get(k, "others")] += 1 if isinstance(k, tuple) else c
        return tuple(got[k] for k in ("probe_copy", "probe_empty", "others")), got["barriers"], got["buffers"]
    for block in run.blocks:
        union, arms = (block, *UNION), {a[2]: a for a in run.found(block, "twice")}
        if not arms or union not in run.arms:
            continue
        seen = {a: [[window(r, a, n) for n in run.windows[r][a]] for r in (0, 1)] for a in (union, *arms.values())}
        copies, _, others = seen[union][0][0][0]
        def wrong(a):
            want = (copies, 0 if a == union else copies, others)
            bad = [(r, x[0]) for r in (0, 1) for x in seen[a][r] if x[0] != want]
            return f"{len(bad)} windows are not {want} copies, empty and other dispatches; the first is {bad[0][1]} on rank {bad[0][0]}" if bad else None
        why = {k: "no copy in the trace" if not copies else wrong(union) or wrong(a) for k, a in arms.items()}
        more = lambda a, k: [statistics.fmean(x[k] for x in seen[a][r]) - statistics.fmean(x[k] for x in seen[union][r]) for r in (0, 1)]
        pair = lambda x: " / ".join(num(v, 0) for v in x)
        for key, a in arms.items():
            row = {"block": run.label(block), "what": TWICE[key], "refused": why[key], "added": copies, "tag": "probe", "terms": [] if why[key] else [(1 / copies, a), (-1 / copies, union)]}
            rows.append(dict(row, steps=more(a, 1), barriers=pair(more(a, 1)), buffers=pair(more(a, 2))))
        if len(arms) == 2 and not any(why.values()):
            rows.append({"block": run.label(block), "what": "before − beside: the step alone", "added": copies, "tag": "probe",
                         "terms": [(1 / copies, arms["before"]), (-1 / copies, arms["beside"])]})
    deltas(run, rows, title)
    for x in rows:
        if rank_0(x) is not None:
            x["whole"] = rank_0(x) * x["added"]
            if x.get("steps") and x["steps"][0] > x["added"] / 10:
                x["step"] = x["whole"] / x["steps"][0]
    return table(title, [("block", "Block", str), ("what", "The empty dispatch", str), ("added", "dispatches more", str), ("barriers", "after a barrier, more (rank 0 / 1)", str),
                         ("buffers", "command buffers more", str), *by_time(3), ("whole", "rank 0 µs per pass", lambda x: num(x, 0)), ("step", "rank 0 µs per barrier more", num),
                         ("refused", "refused", str)], rows,
                 "µs per dispatch: the union of the closure sets with an empty dispatch for every copy − the union. The empty dispatch reads nothing and writes a word, and the traced windows of both "
                 "ranks have exactly one for every copy. Its price holds the command buffers that it adds and the ends that it moves (next table); in wall time also the host's encoding.")


def batch_twice_ends(run):
    """Where the command buffers of the union end, without and with the empty dispatches."""
    rows = []
    for block in run.blocks:
        layers = layer_evaluations(run, block)
        arms = {"the union": (block, *UNION), **{TWICE[a[2]]: a for a in run.found(block, "twice")}}
        if not layers or len(arms) == 1 or arms["the union"] not in run.arms:
            continue
        for name, a in arms.items():
            of, reasons = evaluated(run, a), Counter()
            for buffers in of.values():
                reasons.update(why for *_, why in buffer_ends(run, buffers))
            each = [of.get(layers[n], []) for n in dict(ops.LAYERS)["ordinary"]]
            common, times = Counter(tuple((n, why) for n, _, why in buffer_ends(run, b)) for b in each).most_common(1)[0]
            rows.append({"block": run.label(block), "form": name, "n": sum(len(b) for buffers in of.values() for b in buffers), "buffers": sum(map(len, of.values())),
                         "why": ", ".join(f"{k} ×{n}" for k, n in reasons.most_common()), "each": statistics.fmean(sum(map(len, b)) for b in each),
                         "ends": "; ".join(f"after {n} ({why})" for n, why in common), "share": f"{times} of {len(each)}", "tag": "direct"})
    return table("Where the command buffers end around the empty dispatches", [
        ("block", "Block", str), ("form", "The empty dispatch", str), ("n", "dispatches per pass", str), ("buffers", "command buffers", str), ("why", "they end (why)", str),
        ("each", "dispatches in an ordinary layer", num), ("ends", "a buffer ends in it (why)", str), ("share", "layers alike", str)], rows, "One traced pass on rank 0.")


def batch_steps(run):
    """What a dependent step costs: chains of tiny copies of different length, and the stubbed block by its barriers."""
    rows, flat, title = [], {}, "What a dependent step costs"
    for block in run.blocks:
        tiny = run.found(block, "stub-tiny")
        counts = [run.arms[a]["occurrences"] for a in tiny]
        if len(set(counts)) > 1:
            i = len(rows)
            rows.append({"block": run.label(block), "what": f"a tiny copy in a chain: the slope over {len(tiny)} chains of {min(counts)} to {max(counts)}", "tag": "inference"})
            for by in run.series:
                for r in (0, 1):
                    units = {a: run.units(r, [(1, a)], by) for a in tiny}
                    shared = set.intersection(*(set(u) for u in units.values()))
                    flat.setdefault(by, {})[i, r] = (f"{rows[i]['block']}, chains, rank {r}", {u: fit(counts, [units[a][u] for a in tiny])[0] for u in shared}, tiny)
        union = (block, *UNION)
        steps = [run.counts[r].get((union, n), Counter())["barriers"] for r in (0, 1) for n in run.windows[r].get(union, {})]
        if union in run.arms and steps and min(steps) > 0:
            i, mean = len(rows), statistics.fmean(steps)
            rows.append({"block": run.label(block), "what": f"the union by its {num(mean, 0)} barriers, its copying and waits included", "tag": "inference"})
            for by in run.series:
                for r in (0, 1):
                    flat.setdefault(by, {})[i, r] = (f"{rows[i]['block']}, union, rank {r}", run.units(r, [(1 / mean, union)], by), [union])
    for by, items in flat.items():
        for (i, r), e in run.screened(items, by, title).items():
            rows[i][f"{by}{r}"] = e
    return table(title, [("block", "Block", str), ("what", "Step", str), *by_time(2)], rows,
                 "µs per step. The chains run one step at a time; inside a block other work runs beside a step, so a fusion there saves at most this by its launch.")


def batch_layers(run):
    """What an untouched layer dispatches, by layer type: how much of it is MLX's own, copies and small operations."""
    rows = []
    for block in run.blocks:
        layers = layer_evaluations(run, block)
        if not layers:
            continue
        of = evaluated(run, run.reference(block)[0][1])
        census = defaultdict(Counter)
        for x in run.by_block["census"][block]:
            for g in x["groups"]:
                if not x["stage"] and not g["views"]:
                    census[x["layer"]].update({k: v[0] for k, v in g["ops"].items()})
        for name, ns in ops.LAYERS:
            mine = [e for n in ns for b in of[layers[n]] for e in b]
            own = [e for e in mine if not OURS.match(e["op"])]
            each = lambda xs: len(xs) / len(ns)
            names = Counter(pipeline(e["op"]) for e in own)
            nodes = sum((census[n] for n in ns), Counter())
            rows.append({"block": run.label(block), "type": name, "layers": len(ns), "n": each(mine), "barriers": each([e for e in mine if e["aux"]]),
                         "buffers": sum(len(of[layers[n]]) for n in ns) / len(ns), "own": each(own), "waits": each([e for e in own if e["aux"]]),
                         "names": ", ".join(f"{k} {num(c / len(ns), 1)}" for k, c in names.most_common()) or None,
                         "nodes": ", ".join(f"{k} {num(c / len(ns), 1)}" for k, c in nodes.most_common()) or None, "tag": "direct"})
    return table("Dispatches by layer type, and MLX's own", [
        ("block", "Block", str), ("type", "Layer type", str), ("layers", "layers", str), ("n", "dispatches", num), ("barriers", "after a barrier", num), ("buffers", "command buffers", num),
        ("own", "MLX's own", num), ("waits", "of them after a barrier", num), ("names", "MLX's own pipelines", str), ("nodes", "graph nodes of the working groups", str)], rows,
        "Per layer, one traced pass on rank 0. MLX's own are the copies, casts, fences and small operations that no kernel of ours takes. Graph nodes are not dispatches: views among them run nothing.")


BLOCK = "**the block**"


def batch_rows(run, pass_):
    """Every operator of a pass against its rows (a draft pass: its own, after as many verify rows): levels, steps, and lines within the bands
    where it runs the same kernels as often. Blocks on forced kernels are left to `batch_kernels`."""
    axis, each = ("n", "widths") if pass_ in TRUNKS else ("draft_rows", "depths")
    groups, tables = defaultdict(list), []
    for block, x in run.blocks.items():
        if block[0] == pass_ and run.kernels(block) == RULE:
            groups[x["n"] if pass_ == "draft" else None].append(block)
    for after, blocks in groups.items():
        blocks.sort(key=lambda b: (run.blocks[b][axis], b))
        at = [run.blocks[b][axis] for b in blocks]
        if len(set(at)) < 2:
            continue
        where = f"{pass_}, by {pass_} rows" + (f" at {after} verify rows" if after else "")
        heads = [str(x) if pass_ == "step" else f"{x} ({'-'.join(map(str, run.blocks[b][each]))})" for x, b in zip(at, blocks)]
        kernels = [operators(run, b) for b in blocks]
        single = {a[2] for b in blocks for a in run.found(b, "loo", "group-loo")}
        named = lambda a: f"{a[2]} (set)" if a[1] == "loo-set" and a[2] in single else a[2]  # a set may have an operator's name
        stubs = [{named(a): a for a in run.found(b, "loo", "group-loo", "loo-set")} for b in blocks]
        names = [BLOCK, *dict.fromkeys(k for s in stubs for k in s)]
        mine = {name: [i for i, s in enumerate(stubs) if name == BLOCK or name in s] for name in names}
        terms = {(name, i): run.reference(blocks[i]) + ([] if name == BLOCK else [(-1, stubs[i][name])]) for name in names for i in mine[name]}
        units = {(*k, r): run.units(r, t, "busy") for k, t in terms.items() for r in (0, 1)}
        used = lambda name, *at: [a for i in at for _, a in terms[name, i]]
        runs = lambda name, i: ", ".join(f"{k} ×{n}" for k, n in sorted(kernels[i][name]["kernels"].items())) if name in kernels[i] else ""

        got = run.screened({(name, i, r): (f"{name}, {heads[i]}, rank {r}", u, used(name, i)) for (name, i, r), u in units.items()}, "busy", f"{where}: levels")
        count = lambda name, i: str(sum(kernels[i][name]["kernels"].values())) if i in mine[name] and name in kernels[i] else "—"
        rows = [{"key": name, "calls": " / ".join(count(name, i) for i in range(len(blocks))), "tag": "direct" if name == BLOCK else "probe",
                 **{f"{i}/{r}": dict(e, absolute=name == BLOCK) for (n, i, r), e in got.items() if n == name}} for name in names]
        cost = lambda row: max((e["mean"] for k, e in row.items() if "/" in k and not math.isnan(e["mean"])), default=0)
        rows.sort(key=lambda row: (row["key"] != BLOCK, -cost(row)))
        tables.append(table(f"{where}: levels", [("key", "Operator or set", str), ("calls", "calls per pass", str)] + [(f"{i}/{r}", f"{h}, rank {r}", lambda e: shown(e, 1))
                      for i, h in enumerate(heads) for r in (0, 1)], rows, "µs per pass: the block itself, then block − stubbed."))

        steps = [(name, i, j) for name in names for i, j in zip(mine[name], mine[name][1:])]
        moved = {}
        for name, i, j in steps:
            for r in (0, 1):
                x, y = units[name, i, r], units[name, j, r]
                moved[name, i, j, r] = (f"{name}, {heads[i]} → {heads[j]}, rank {r}", {u: y[u] - x[u] for u in x.keys() & y.keys()}, used(name, i, j))
        got, rows = run.screened(moved, "busy", f"{where}: steps"), []
        for name, i, j in steps:
            a, b = runs(name, i), runs(name, j)
            row = {"key": name, "edge": f"{heads[i]} → {heads[j]}", "from": i, "change": "" if a == b else f"{a} → {b}", "tag": "probe"}
            for r in (0, 1):
                e, whole = got.get((name, i, j, r)), got.get((BLOCK, i, j, r))
                row[f"d{r}"] = e
                row[f"share{r}"] = e["mean"] / whole["mean"] * 100 if e and whole and whole["mean"] else None
            rows.append(row)
        rows.sort(key=lambda x: (x["from"], x["key"] != BLOCK, -(x["share0"] or 0)))
        tables.append(table(f"{where}: steps", [("key", "Operator or set", str), ("edge", "Step", str), ("change", "kernels or calls that change", str),
                      ("d0", "rank 0 µs", lambda e: shown(e, 1)), ("d1", "rank 1 µs", lambda e: shown(e, 1)),
                      ("share0", "rank 0 % of the block's step", num), ("share1", "rank 1 %", num)], rows,
                      "Level after − level before, by pairs of rounds. Sets and groups hold operators that also stand alone: shares do not add up to 100."))

        lines, flat = [], {}
        for name in names:
            for sig, band in groupby(mine[name], lambda i: runs(name, i)):
                band = list(band)
                if not sig:  # a set, or MLX's own work
                    continue
                xs = [at[i] for i in band]
                row = {"key": name, "kernels": sig, "at": ", ".join(map(str, xs)), "tag": "inference"}
                lines.append(row)
                for r in (0, 1) if len(set(xs)) > 1 else ():
                    shared, arms = set.intersection(*(set(units[name, i, r]) for i in band)), used(name, *band)
                    fits = {u: fit(xs, [units[name, i, r][u] for i in band]) for u in shared}
                    for k, what in ((1, "fixed"), (0, "per row")):
                        flat[len(lines) - 1, "ba"[k], r] = (f"{name}, rows {row['at']}, {what}, rank {r}", {u: f[k] for u, f in fits.items()}, arms)
                    kept = shared - {n - n % 2 for *_, n in run.flagged(set(arms))}
                    if len(set(xs)) > 2 and kept:
                        mean = [statistics.fmean(units[name, i, r][u] for u in kept) for i in band]
                        b, a = fit(xs, mean)
                        row[f"off{r}"] = max(abs(y - a - b * x) for x, y in zip(xs, mean))
        for (i, k, r), e in run.screened(flat, "busy", f"{where}: lines").items():
            lines[i][f"{k}{r}"] = e
        tables.append(table(f"{where}: fixed and per row, within a band", [
            ("key", "Operator", str), ("kernels", "Kernels", str), ("at", "Rows", str)] + [c for r in (0, 1) for c in (
                (f"a{r}", f"rank {r} fixed µs", lambda e: shown(e, 1)), (f"b{r}", f"rank {r} µs per row", shown), (f"off{r}", f"rank {r} largest miss µs", num))], lines,
            "Least squares per pair of rounds over the blocks where the operator runs the same kernels equally often; no line crosses a change. "
            "Fixed is the line at 0 rows, not a launch cost. One row count: no line. Three or more: how far a level is off the line."))
    return tables


def batch_alone(run):
    rows = []
    for block in run.blocks:
        arms = {name: {a[2]: a for a in run.found(block, name)} for name in ("iso", *COPIES, *CONTROLS)}
        for key, iso in arms["iso"].items():
            at = lambda what, terms, **more: rows.append({"block": run.label(block), "key": key, "what": what, "count": count, "terms": terms, "tag": "probe", **more})
            count = run.arms[iso]["occurrences"]
            links = arms["iso-links"].get(key)
            at("alone" + (", links taken off" if links else ", links included"), [(1, iso)] + ([(-1, links)] if links else []))
            chain, tiny = arms["stub-chain"].get(key), arms["stub-tiny"].get(key)
            if chain and tiny:
                at("its stubs' copying", [(1, chain), (-1, tiny)], copied=run.arms[chain]["copied_bytes"] / 1e6)
        for name in CONTROLS:
            for key, a in arms[name].items():
                count = run.arms[a]["occurrences"]
                rows.append({"block": run.label(block), "key": key, "what": name, "count": count, "terms": [(1, a)], "bytes": (run.arms[a]["bytes"] or 0) / 1e6,
                             "tag": "control"})
    deltas(run, rows, "Alone, and the controls")
    alone = {(x["block"], x["key"]): rank_0(x) for x in rows if x["what"].startswith("alone")}
    for x in rows:
        mine, iso = rank_0(x), alone.get((x["block"], x["key"]))
        if mine:
            x["each"] = mine / x["count"]
            if iso and iso > 0 and not x["what"].startswith("alone"):
                x["ratio"] = mine / iso
            if x.get("bytes") or x.get("copied"):
                x["gbs"] = (x.get("bytes") or x.get("copied")) * 1e3 / mine
    rows.sort(key=lambda x: (x["block"], x["key"]))
    return table("Alone, and the controls", [
        ("block", "Block", str), ("key", "Operator", str), ("what", "Chain", str), ("count", "calls", str),
        *by_time(), ("each", "rank 0 µs each", num), ("ratio", "÷ alone", num), ("bytes", "logical MB", num), ("copied", "MB copied", num), ("gbs", "rank 0 GB/s", lambda x: num(x, 0))], rows,
        "µs per chain over all layers. `alone` is iso − exactly the copies that order it, so the chain's start and end are in neither; the "
        "controls still hold theirs.")


def batch_sums(run):
    rows = []
    for block in run.blocks:
        ref = run.reference(block)
        for unit in run.found(block, "sum-unit"):
            stub = [a for a in run.found(block, "loo") if a[2] == unit[2]]
            parts = [("exchange: real − unit", ref + [(-1, unit)])]
            if stub:
                parts += [("staging and add over a copy: unit − stub", [(1, unit), (-1, stub[0])])]
            rows += [{"block": run.label(block), "key": unit[2], "what": what, "count": run.arms[unit]["occurrences"], "terms": terms, "tag": "probe"} for what, terms in parts]
    return table("TP sums", [("block", "Block", str), ("key", "Sum", str), ("what", "Part", str), ("count", "sums", str), *by_time()], deltas(run, rows, "TP sums"),
                 "The unit has the peer's partial in place, striped over the links as the real sum. The exchange is what shows of it, skew included, not wire time.")


def edge_bytes(run, block, key):
    """Of a merged pair of operators, per pass: MB that the first calls write, and MB of that which the second bind without anything between."""
    census = run.by_block["census"][block]
    wrote = direct = 0
    for x in census:
        first = census[x["merge_from"]] if x["merge_from"] is not None else None
        if first and f"{first['op']}+{x['op']}" == key:
            origin = {f"op:{first['ord']}", f"sum:{first['ord']}"}
            wrote += sum(b["bytes"] for b in first["outputs"])
            direct += sum(b["bytes"] for b in x["inputs"] if b["from"] in origin)
    return wrote / 1e6, direct / 1e6


def evaluated(run, arm):
    """An arm's first traced pass on rank 0 as MLX encoded it: {n: the command buffers of its n-th evaluation, each a list of dispatches}. Empty when the
    trace does not say where evaluations end."""
    signals, out = sorted(run.encoding["gpu_event_signal"][0]), defaultdict(list)
    for a, b in run.encoded(arm)[:1] if signals else ():
        for i, buffer in groupby(run.dispatched(a, b), key=lambda e: e["id"]):
            out[bisect_left(signals, i)].append(list(buffer))
    return {n - min(out): buffers for n, buffers in out.items()}


def layer_evaluations(run, block):
    """Which evaluations of a pass through the trunk are its forty layers; [] when they cannot be told."""
    ref = run.reference(block)
    of = evaluated(run, ref[0][1]) if ref and block[0] in TRUNKS else {}
    layers = sorted(n for n, buffers in of.items() if any("hc_post" in e["op"] for b in buffers for e in b))
    return layers if len(layers) == 40 == layers[-1] - layers[0] + 1 else []


def buffer_ends(run, buffers):
    """((dispatches so far, the last one's name, why the buffer ended there), ...) of the command buffers of one evaluation or several. NAME #N is the
    N-th of that name's dispatches, where there are more."""
    out, names, signals, reasons = [], [], *(run.encoding[name][0] for name in ("gpu_event_signal", "gpu_commit_reason"))
    of = Counter(pipeline(e["op"]) for b in buffers for e in b)
    for b in buffers:
        names += [pipeline(e["op"]) for e in b]
        last = names[-1] + (f" #{names.count(names[-1])}" if of[names[-1]] > 1 else "")
        why = {1: "dispatches", 2: "size", 3: "dispatches and size"}.get(reasons.get(b[-1]["id"]), "the evaluation's end" if b[-1]["id"] in signals else "a commit")
        out.append((len(names), last, why))
    return tuple(out)


def show_ends(found):
    return "; ".join(f"after {n}, {name} ({why})" for n, name, why in found)


def untouched_before(buffers):
    """What lies before each end of a buffer inside a layer, in words that hold for any number of stubs: how many untouched dispatches, the last of them, and
    whether a stub comes later."""
    names = [[pipeline(e["op"]) for e in b] for b in buffers]
    out, before = [], []
    for i, some in enumerate(names[:-1]):
        before += [x for x in some if x != STUB]
        out.append((len(before), before[-1] if before else None, any(STUB in later for later in names[i + 1:])))
    return out


def batch_buffers(run):
    """Where the command buffers of an untouched pass end, by layer type."""
    rows = []
    for block in run.blocks:
        layers = layer_evaluations(run, block)
        if not layers:
            continue
        of = evaluated(run, run.reference(block)[0][1])
        some = lambda keep: [b for n, buffers in sorted(of.items()) if keep(n) for b in buffers]
        parts = [("before the layers", {"—": some(lambda n: n < layers[0])}), *((name, {str(n): of[layers[n]] for n in ns}) for name, ns in ops.LAYERS),
                 ("behind the layers: head and what follows", {"—": some(lambda n: n > layers[-1])})]
        for name, each in parts:
            alike = defaultdict(list)
            for n, buffers in each.items():
                if buffers:
                    alike[buffer_ends(run, buffers), sum(not OURS.match(e["op"]) for b in buffers for e in b)].append(n)
            rows += [{"block": run.label(block), "type": name, "layers": ", ".join(ns), "n": found[-1][0], "own": own, "buffers": len(found), "ends": show_ends(found),
                      "tag": "direct"} for (found, own), ns in alike.items()]
    return table("Where the command buffers end in the untouched block", [
        ("block", "Block", str), ("type", "Layer type or part", str), ("layers", "Layers", str), ("n", "dispatches", str), ("own", "of them MLX's own", str),
        ("buffers", "command buffers", str), ("ends", "a buffer ends (why)", str)], rows,
        "One traced pass on rank 0. Dispatches are numbered from the layer's first, MLX's own copies, casts and fences included; a layer is one evaluation, so a new buffer begins with it. MLX "
        "ends a buffer behind the primitive that brings it over 32 dispatches, or over 512 Mi elements in the arrays bound, and at the end of an evaluation.")


def batch_boundaries(run):
    rows, where = [], []
    for block in run.blocks:
        forms = {name: {a[2]: a for a in run.found(block, name)} for name in FORMS}
        layers, label = layer_evaluations(run, block), run.label(block)
        for key, first in forms["separate"].items():
            arms = {name: forms[name][key] for name in FORMS if key in forms[name]}
            count = {name: sum(len(run.dispatched(*w)) for w in run.encoded(a)[:1]) for name, a in arms.items()}
            passes = {name: evaluated(run, a) for name, a in arms.items()} if layers else {}
            mine = sorted({n for n in run.arms[first]["layers"] if n < 40}) if layers else []  # an operator of two calls names its layers twice
            typical = [n for n in mine if n in dict(ops.LAYERS)["ordinary"]] or mine
            wrote, direct = edge_bytes(run, block, key)
            for name, a in arms.items():
                at = lambda n, form=name: passes[form].get(layers[n], [])
                moved = [n for n in mine if untouched_before(at(n)) != untouched_before(at(n, "separate"))]
                if typical:
                    common, times = Counter(buffer_ends(run, at(n)) for n in typical).most_common(1)[0]
                    where.append({"block": label, "key": key, "form": name, "n": count[name], "each": statistics.fmean(sum(map(len, at(n))) for n in typical),
                                  "buffers": statistics.fmean(len(at(n)) for n in typical), "ends": show_ends(common), "share": f"{times} of {len(typical)}",
                                  "moved": None if name == "separate" else f"**moved in {len(moved)} of {len(mine)} layers**" if moved else "nowhere", "tag": "direct"})
                if name != "separate":
                    rows.append({"block": label, "key": key, "what": f"separate − {name}", "count": run.arms[first]["occurrences"], "wrote": wrote, "direct": direct,
                                 "copied": run.arms[first]["copied_bytes"] / 1e6, "fewer": count["separate"] - count[name],
                                 "moved": (f"**in {len(moved)} of {len(mine)} layers**" if moved else "nowhere") if mine else None,
                                 "terms": [(1, first), (-1, a)], "tag": "probe"})
    deltas(run, rows, "Boundaries")
    for x in rows:
        if m := rank_0(x):
            x["each"] = m / x["count"]
    return [table("Boundaries", [
        ("block", "Block", str), ("key", "Edge", str), ("what", "", str), ("count", "places", str), *by_time(), ("each", "rank 0 µs each", num),
        ("fewer", "dispatches fewer per pass", str), ("moved", "a buffer's end moves", str), ("wrote", "MB the first writes", num),
        ("direct", "of it, MB the second binds", num), ("copied", "MB both copy", num)], rows,
        "What removing the boundary saves: two copy stubs − one stub with the same outputs. − merge also takes a dispatch out, which can move the end of a command buffer; where it does, the row "
        "holds that too and is not the boundary's. − merge-pad has a tiny dispatch beside the stub instead: the boundary with the end where it was, less that dispatch. A chunked operator's edge "
        "is its last chunk's. What the second does not bind directly reaches it through MLX's work (slices, joins, casts), or goes elsewhere."),
        table("Where the command buffers end in the merge arms", [
            ("block", "Block", str), ("key", "Edge", str), ("form", "Form", str), ("n", "dispatches per pass", str), ("each", "per layer", num),
            ("buffers", "command buffers per layer", num), ("ends", "a buffer ends (why)", str), ("share", "layers alike", str), ("moved", "against separate", str)], where,
            "One traced pass on rank 0, over the ordinary layers with the edge, or all layers with it where no ordinary one has it. The commonest pattern is shown. An end has moved when other untouched "
            "dispatches lie before it, or the edge's last stub on its other side; “moved” counts all layers with the edge.")]


def batch_kernels(run):
    """Blocks of the same rows on other kernels: their untouched arms against each other."""
    rows, title = [], "Kernels against each other"
    for (pass_, n, *_), blocks in run.alike().items():
        rule = blocks.pop(RULE, None)
        ref, base = run.reference(rule) if rule else [], run.by_block["routes"][rule] if rule else []
        for name, block in blocks.items():
            if not ref or not run.reference(block):
                continue
            row, mine = {"pass": pass_, "n": n, "key": name, "terms": run.reference(block) + [(-c, a) for c, a in ref], "tag": "probe"}, run.by_block["routes"][block]
            row["whole"] = statistics.fmean(run.units(0, ref, "busy").values() or [math.nan])
            if base and [x["layer"] for x in mine] == [x["layer"] for x in base]:
                other = [x["layer"] for x, y in zip(mine, base) if x["ids"] != y["ids"]]
                row["routes"] = f"**differ in {len(other)} of {len(base)} layers, first in {other[0]}**" if other else "equal"
                row.update({k: sum(x[k] - y[k] for x, y in zip(mine, base)) for k in ("distinct", "up_items", "down_items")})
            rows.append(row)
    rows.sort(key=lambda x: (x["pass"], x["key"], x["n"]))
    deltas(run, rows, title)
    for x in rows:
        if rank_0(x) is not None:
            x["share"] = rank_0(x) / x["whole"] * 100
    return table(title, [("pass", "Pass", str), ("n", "Rows", str), ("key", "Kernels", str), *by_time(), ("share", "rank 0 % of the block", num), ("routes", "routes", str),
                         ("distinct", "distinct experts more", str), ("up_items", "Σ⌈n/2⌉ more", str), ("down_items", "Σ⌈n/4⌉ more", str)], rows,
                 "The untouched block on these kernels − the one on production's, by pairs of rounds: negative is faster. Kernels of other last bits can change routes: then the difference holds "
                 "other experts' work too, over all layers as many more as the last columns say. The passes are those of the grouped kernels, also for a block that runs one per slot.")


def batch_variants(run):
    """Other kernels of the same bits against production's, in place and alone."""
    rows = []
    for block in run.blocks:
        named = lambda arm: {a[2]: a for a in run.found(block, arm)}
        iso, off = named("iso"), [(-c, a) for c, a in run.reference(block)]
        for arm in ("variant", "iso-variant"):
            for key, a in named(arm).items():
                op, name = key.rsplit("/", 1)
                what, base = ("in place − the block", off) if arm == "variant" else ("alone − production's kernel alone", [(-1, iso[op])]) if op in iso else ("alone, links included", [])
                rows.append({"block": run.label(block), "key": op, "name": name, "what": what, "count": run.arms[a]["occurrences"],
                             "terms": [(1, a), *base], "tag": "probe" if arm == "variant" else "control"})
    rows.sort(key=lambda x: (x["block"], x["key"], x["name"]))
    title = "Other kernels at the same rows"
    return table(title, [("block", "Block", str), ("key", "Operator", str), ("name", "Kernel", str), ("what", "", str), ("count", "calls", str), *by_time()],
                 deltas(run, rows, title), "Byte-equal to production's kernel.")


def batch_subsets(run):
    """The grouped MoE alone on subsets of one block's rows, and the time of a distinct expert (f) and of each further weight pass (r) from the
    differences between subsets of as many rows, in which the chain's links and all that depends on the row count cancel."""
    rows, fits, flat = [], [], {}
    mean = lambda cs, f: statistics.fmean(map(f, cs))
    distinct, again = (lambda c: c["u"]), (lambda c: c["again"])
    for block, cases in run.by_block["moe_subset"].items():
        arms = {(a[1], a[2]): a for a in run.found(block, *MOE)}
        for stage in ("moe-up", "moe-down"):
            mine, link = [c for c in cases if c["arm"] == stage and (stage, c["key"]) in arms], arms.get(("moe-link", stage[4:]))
            by_n = defaultdict(list)
            for c in mine:
                u, p = (statistics.fmean(c[k]) for k in ("distinct", "passes"))
                c.update(u=u, again=p - u, kind=c["key"].split(":")[1])
                rows.append({"key": stage, "n": c["rows"], "kind": c["kind"], "u": u, "p": p, "again": p - u, "tag": "control",
                             "terms": [(1, arms[stage, c["key"]])] + ([(-1, link)] if link else [])})
                if c["kind"] not in ("trim", "all"):
                    by_n[c["rows"]].append(c)
            off = lambda c, f: f(c) - mean(by_n[c["rows"]], f)  # from the mean of the subsets of as many rows
            train = [c for cs in by_n.values() for c in cs]
            xs = [(off(c, distinct), off(c, again)) for c in train]
            uu, vv, uv = (sum(f(a, b) for a, b in xs) for f in (lambda a, b: a * a, lambda a, b: b * b, lambda a, b: a * b))
            det, shared = uu * vv - uv * uv, uv * uv / (uu * vv) if uu * vv else 1.0
            row = {"key": stage, "at": ", ".join(map(str, by_n)), "shared": shared, "tag": "inference"}
            fits.append(row)
            if shared > 0.98:
                row["miss"] = "not separable"
                continue
            used = [arms[stage, c["key"]] for c in mine]
            spiked = {n - n % 2 for *_, n in run.flagged(set(used))}
            for r in (0, 1):
                t = {c["key"]: run.units(r, [(1, arms[stage, c["key"]])], "busy") for c in mine}
                f, g, miss = {}, {}, defaultdict(list)
                for unit in set.intersection(*(set(v) for v in t.values())):
                    at = lambda c: t[c["key"]][unit]
                    uy, vy = (sum(x[k] * off(c, at) for x, c in zip(xs, train)) for k in (0, 1))
                    f[unit], g[unit] = (vv * uy - uv * vy) / det, (uu * vy - uv * uy) / det
                    for c in mine:
                        if c["kind"] == "trim" and by_n[c["rows"]] and unit not in spiked:
                            miss[c["rows"]].append((off(c, at) - f[unit] * off(c, distinct) - g[unit] * off(c, again)) / at(c) * 100)
                flat.update({(len(fits) - 1, k, r): (f"{stage}, {k}, rank {r}", v, used) for k, v in (("f", f), ("r", g))})
                row[f"miss{r}"] = ", ".join(f"{n}: {statistics.fmean(v):+.1f}" for n, v in miss.items()) or None
    for (i, k, r), e in run.screened(flat, "busy", "Grouped MoE: time per distinct expert and per further pass").items():
        fits[i][f"{k}{r}"] = e
    heads = {"f": "µs per distinct expert (f)", "r": "µs per further pass (r)"}
    return [table("Grouped MoE alone, on subsets of the rows", [
        ("key", "Stage", str), ("n", "Rows", str), ("kind", "Subset", str), ("u", "distinct U", num), ("p", "passes P", num), ("again", "P − U", num), *by_time()],
        deltas(run, rows, "Grouped MoE alone, on subsets of the rows"), "µs per chain over all layers, links taken off unless their own chain is refused above; U and P are means over the layers."),
        table("Grouped MoE: time per distinct expert and per further pass", [
            ("key", "Stage", str), ("at", "Rows", str), ("shared", "r² of U and P − U", num)] + [c for r in (0, 1) for c in (
                *((f"{k}{r}", f"rank {r} {heads[k]}", shown) for k in "fr"), (f"miss{r}", f"rank {r} trimmed block's miss, % by rows", str))] + [("miss", "", str)], fits,
        "Least squares over the differences between subsets of as many rows, per pair of rounds, in GPU-busy time; all layers together. The trimmed blocks are not in the fit.")]


def batch_routes(run):
    rows = []
    for block, layers in run.by_block["routes"].items():
        parts = [("all layers", layers)] if block[0] in TRUNKS else [(f"stage {x['layer']}", [x]) for x in layers]
        for name, xs in parts:
            experts = Counter()
            for x in xs:
                experts.update({int(n): e for n, e in x["experts_by_rows"].items()})
            mean = lambda f: statistics.fmean(f(x) for x in xs)
            rows.append({"block": run.label(block), "part": name, "routes": mean(lambda x: len(x["ids"])), "distinct": mean(lambda x: x["distinct"]),
                         "least": min(x["distinct"] for x in xs), "most": max(x["distinct"] for x in xs), "up": mean(lambda x: x["up_items"]),
                         "down": mean(lambda x: x["down_items"]), "hist": ", ".join(f"{n}: {e / len(xs):.1f}" for n, e in sorted(experts.items())), "tag": "direct"})
    return table("Routed experts", [("block", "Block", str), ("part", "", str), ("routes", "routes", num), ("distinct", "distinct experts U", num), ("least", "least", str),
                                    ("most", "most", str), ("up", "Σ⌈n/2⌉", num), ("down", "Σ⌈n/4⌉", num), ("hist", "experts by rows routed to them", str)], rows,
                 "Means over layers. Σ⌈n/2⌉ and Σ⌈n/4⌉ are the weight passes of the grouped up and down.")


def batch_passes(run):
    """The weight passes of the MoE in every layer of a plain step: the routed experts' from the routes, the shared expert's from its launches."""
    out, kinds = [], {n: name for name, ns in ops.LAYERS for n in ns}
    for block in (b for b in run.blocks if b[0] == "step"):
        read = defaultdict(Counter)
        for x in run.by_block["census"][block]:
            stage, _, way = x["op"].partition(" ")
            if x["kernel"] != "native" and stage in ("shared", "routed") and way in ("up", "down"):
                mb = weights_read(run, block, x) / 1e6
                read[x["layer"]].update({x["op"] + " MB": mb, x["op"]: round(mb * 1e6 / sum(b["bytes"] for b in x["inputs"] if kind_of(x, b) == "W")) if stage == "shared" else 0})
        rows = [{"layer": r["layer"], "type": kinds.get(r["layer"]), "routes": len(r["ids"]), "distinct": r["distinct"], "up": r["up_items"], "down": r["down_items"],
                 "hist": ", ".join(f"{n}: {e}" for n, e in sorted(r["experts_by_rows"].items(), key=lambda kv: int(kv[0]))), **read[r["layer"]], "tag": "logical"}
                for r in run.by_block["routes"][block]]
        if rows:
            total = sum((Counter({k: v for k, v in x.items() if k != "layer" and isinstance(v, (int, float))}) for x in rows), Counter())
            rows.append({**total, "layer": "**all**", "tag": "logical"})
        out.append(table(f"{run.label(block)}: weight passes of the MoE by layer", [
            ("layer", "Layer", str), ("type", "Type", str), ("routes", "routes", str), ("distinct", "distinct experts U", str), ("hist", "experts by rows routed to them", str),
            ("up", "Σ⌈n/2⌉", str), ("down", "Σ⌈n/4⌉", str), *((f"{op} MB", f"{op} reads MB", num) for op in ("routed up", "routed down")),
            *(c for op in ("shared up", "shared down") for c in ((op, f"{op} passes", str), (f"{op} MB", f"{op} reads MB", num)))], rows,
            "This rank's halves of the weights, from bindings and launches: not measured traffic. The grouped up reads an expert once per two of its routes and the down once per four, so the sums are their passes; a kernel per slot "
            "reads it once per route instead. —: a kernel that holds the shared and the routed expert at once."))
    return out

def batch_encoded(run):
    """What MLX really encoded in the untouched block, and what a stubbed one still runs."""
    rows = []
    for block in run.blocks:
        arms = {"the block": [a for _, a in run.reference(block)], "natives": run.found(block, "natives"),
                "union": [a for a in run.found(block, "loo-set") if a[2] == "union"], **{f"union, an empty dispatch {k}": [a for a in run.found(block, "twice") if a[2] == k] for k in TWICE}}
        for name, arms in arms.items():
            windows = [w for a in arms for w in run.encoded(a)]
            kinds = defaultdict(Counter)
            for a, b in windows:
                mine = run.dispatched(a, b)
                for e in mine:
                    kinds[pipeline(e["op"])].update(n=1, barriers=e["aux"])
                kinds["**all**"].update(n=len(mine), barriers=sum(e["aux"] for e in mine), buffers=len({e["id"] for e in mine}))
            for kernel, c in sorted(kinds.items(), key=lambda kv: -kv[1]["n"]):
                rows.append({"block": run.label(block), "arm": name, "kernel": kernel, "tag": "direct", **{k: v / len(windows) for k, v in c.items()}})
    return table("Dispatches encoded", [("block", "Block", str), ("arm", "Arm", str), ("kernel", "Pipeline", str), ("n", "dispatches", num), ("barriers", "after a barrier", num),
                                        ("buffers", "command buffers", num)], rows, "Rank 0, means over the first two rounds. In the union, a kernel besides the "
                 "copy stubs is one that the sets did not take.")


STUB = "copy stubs"  # and the empty dispatches beside or before them
OURS = re.compile("custom_kernel_|tpc_")  # the pipelines that are not MLX's own


def pipeline(name):
    """The stubs, one name; a custom kernel without its shapes; MLX's own as brief_name has them."""
    if "probe_copy" in name or "probe_empty" in name:
        return STUB
    short = ops.brief_name(name)
    return re.sub(r"_(b?float|u?int)\d*(_t)?c?(_.*|$)", "", short) if name.startswith("custom_kernel_") else short


def batch(path, cpu=None, force=False, cores=None, core_count=None):
    run = Batch(path)
    checks = gate(run, cpu, cores, core_count)
    failed = [x for x in checks if x["ok"] != "yes"]
    reasons = "; ".join(f"{x['what']}: {'—' if x['value'] is None else num(x['value'])} ({x['limit']})" + (f", rank {x['rank']}" if x["rank"] is not None else "")
                        + (f", {x['block']}" if x["block"] else "") for x in failed)
    verdict = f"**Gate: refused** ({len(failed)} of {len(checks)} checks): {reasons}." if failed else f"**Gate: accepted** ({len(checks)} checks)."
    if not failed and any(x.get("busy") for x in checks):
        verdict += f" Other processes took more than {FOREIGN:g} cores: only differences between arms of this launch count, no level of a whole block."
    head = [table("Gate", [("what", "Check", str), ("block", "Block", str), ("rank", "Rank", str), ("value", "value", num), ("limit", "limit", str), ("ok", "passes", str)], checks,
                  "Of the whole launch, before any effect is read. What could not be checked does not pass.")]
    rep = lambda notes, tables: dict(report="ops", title="Operators of a batched call in place", run=run.path, snapshot=run.snapshot, accepted=not failed,
                                     notes=[verdict, *notes, *run.notes()], tables=head + tables)
    if failed and not force:
        return rep(["No effects are printed. `--force` prints them; no part of this launch may be used or pooled."], batch_flags(run)[:1])
    tables = [batch_blocks(run), batch_kernels(run), batch_closure(run), batch_twice(run), batch_twice_ends(run), batch_steps(run), *(batch_work(run, b) for b in run.blocks),
              *(t for p in (*TRUNKS, "draft") for t in batch_rows(run, p)),
              batch_alone(run), batch_sums(run), *batch_boundaries(run), batch_buffers(run), batch_layers(run), batch_variants(run), *batch_subsets(run), batch_routes(run), *batch_passes(run),
              batch_encoded(run)]
    full = lambda b, r: [w for _, a in run.reference(b) for w in run.windows[r][a].values()]
    tables += [ops.layer_table(f"{run.label(b)}: GPU time by layer", [("full", [ops.layers_in(run, r, full(b, r)) for r in (0, 1)])]) for b in run.blocks if b[0] in TRUNKS]
    tables += [batch_fingerprints(run), *batch_flags(run)]
    return rep(["**Printed with `--force`: diagnostics only.**"] if failed else [], tables)


def batch_flags(run):
    """What the rule for spikes took out, and from where."""
    windows = [{"id": x["id"], "block": run.label(arm[0]), "arm": arm[1], "key": arm[2], "rank": r, "round": n, "us": x["value"], "median": x["median"],
                "limit": x["limit"], "tag": "direct"} for (arm, r, n), x in run.flags.items()]
    windows.sort(key=lambda x: int(x["id"][1:]))
    value = lambda e: "—" if math.isnan(e["mean"]) else est(e, 2)
    return [table("Flagged windows", [
        ("id", "", str), ("block", "Block", str), ("arm", "Arm", str), ("key", "Key", str), ("rank", "Rank", str), ("round", "Round", str),
        ("us", "µs", num), ("median", "median of its arm", num), ("limit", "limit", num)], windows,
        "GPU-busy time further from the median of its arm and rank than max(1 ms, 8 × 1.4826 × MAD)."),
        table("Contrasts without their flagged pairs", [
            ("table", "Table", str), ("row", "Contrast", str), ("by", "Time", str), ("flags", "Flags", str), ("pairs", "Rounds left out", str), ("kept", "pairs left", str),
            ("clean", "without them, µs", value), ("all", "all pairs, µs", value)], run.drops,
        "A pair of rounds is left out on both ranks when either flags a window of any arm in the contrast. The estimate without them counts, unless fewer than "
        "six pairs are left or an arm has more than two flagged windows on a rank: then it is unresolved.")]


def batch_fingerprints(run):
    rows = [{"what": f"{a[2]}, rank {r}", "us": statistics.median(v.values()), "spread": spread(list(v.values())), "tag": "control"}
            for r in (0, 1) for a, v in run.series["wall"][r].items() if a[1] == "fingerprint"]
    return table("Fingerprint", ops.FINGER, rows, "For comparing launches; never a correction.")


# --- static -----------------------------------------------------------------------------------------------------------

SHORT = {"BF16": "bf16", "F32": "f32", "U8": "u8", "U32": "u32", "I32": "i32", "I64": "i64", "Bool": "bool"}
KV = re.compile(r"(w\d|k\d|window_all|win|pooled(_all)?|keys)$")  # of the attention and index kernels
PARTS = [("prologue", 41), ("window only", 0), ("window only, Engram", 1), ("ratio-2 keys and index source", 2), ("ordinary, ratio 2", 3),
         ("ratio-2 keys and index source, Engram", 14), ("ratio-1 keys and index source", 20), ("ordinary, ratio 1", 21), ("first candidate selection", 24),
         ("candidate selection", 28), ("ordinary, tapped", 37), ("head", 40)]
SOURCE = ("leo_batch_project", "leo_batch_row", "leo_batch_key", "leo_batch_gather")  # the source layers of a verify, for all its streams


def kind_of(x, b):
    """What an input is: an activation computed in this pass, a cache slot, or a weight or constant."""
    if x["kernel"] in ("mlx_quantized_matmul", "mlx_einsum", "mlx_gemv") and b["name"] != "in0":
        return "W"  # also when a reshape gave it
    reads_kv = re.search("attn|vmq|index", x["kernel"])
    slot = x["kernel"] in SOURCE and re.fullmatch(r"(slot|kv|gate)\d", b["name"]) or x["kernel"] == "leo_batch_window" and re.fullmatch(r"s\d", b["name"])
    if slot or reads_kv and KV.fullmatch(b["name"]) or x["kernel"] == "mlx_sdpa" and b["name"] == "in1":
        return "KV"
    return "W" if b["from"] == "leaf" and b["bytes"] > 64 else "A"


# What a kernel's name on the census is called in the trace, where one dispatch stands for the call; and the kernels that run on the tensor unit
# without saying so in their name.
TRACED = {"mlx_quantized_matmul": r"mxfp8_qm", "mlx_gemv": r"gemv_", "mlx_einsum": r"steel_gemm.*_bfloat16_bfloat16", "sum_partial": r"tpc_",
          "leo_native_head": r"custom_kernel_leo_native_head_(?!pack)"}
NATIVE = ("leo_native_sums", "leo_native_wqb_rope", "leo_native_woa", "leo_native_shared_up", "leo_native_shared_down")
TENSOR = ("leo_index_ragged_full", "leo_index_ragged_cand", "leo_native_head", *NATIVE)


def traced(run, block):
    """{ord: its dispatch in the first traced untouched pass on rank 0}: the k-th call of a kernel is the k-th dispatch of its pipelines (the
    chunks of one operator in the order MLX encoded them), where there are as many."""
    a, b = run.encoded(run.reference(block)[0][1])[0]
    ran = [e for e in run.dispatches[0] if a <= e["start_ns"] < b]
    calls = defaultdict(list)
    for x in run.by_block["census"][block]:
        calls[x["kernel"]].append(x["ord"])
    out = {}
    for kernel, ords in calls.items():
        name = re.compile(TRACED.get(kernel) or rf"custom_kernel_{re.escape(kernel)}(_|$)")
        mine = [e for e in ran if name.match(e["op"])]
        if len(mine) == len(ords):
            out.update(zip(ords, mine))
    return out


def one_product(x):
    """A kernel of two products without its second: it binds the first one's weights again and never reads them there."""
    none = {"leo_tile_pair": ("yb", x["inputs"][0]["shape"][:1]), "leo_native_sums": ("yb", [1]), "leo_batch_project": ("gate", [1])}.get(x["kernel"])
    return none is not None and none in [(b["name"], b["shape"]) for b in x["outputs"]]


def routes_of(run, block, x):
    """The routes that a call of the MoE takes."""
    routes = [r for r in run.by_block["routes"][block] if r["layer"] == (x["part"] if x["stage"] else x["layer"])]
    return routes[0] if routes else dict(ids=[], up_items=0, down_items=0)

def weights_read(run, block, x):
    """Bytes of weights that the kernel reads, every pass counted: of the bound expert stacks the routed experts only."""
    unread = ("wb", "sb", "wgate") if one_product(x) else ()
    bound = [b for b in x["inputs"] if kind_of(x, b) == "W" and b["name"] not in unread]
    if x["kernel"] in ("leo_moe_grouped_up", "leo_moe_grouped_down"):
        items = routes_of(run, block, x)["up_items" if x["kernel"].endswith("up") else "down_items"]
        return sum(b["bytes"] / b["shape"][0] * items for b in bound if len(b["shape"]) == 3)
    if stacks := [b for b in bound if len(b["shape"]) == 3]:  # a kernel per slot: every route reads its expert; a shared expert in the same kernel is read once
        return sum(b["bytes"] / b["shape"][0] for b in stacks) * len(routes_of(run, block, x)["ids"]) + sum(b["bytes"] for b in bound if b not in stacks)
    tiles = x["kernel"].startswith("leo_moe_grouped_shared") or x["kernel"] in NATIVE  # each block of rows reads them again
    axis = int(not x["kernel"].startswith("leo_moe_grouped_shared_up"))
    passes = math.ceil(x["grid"][axis] / x["threadgroup"][axis]) if tiles else 1
    if x["kernel"] in ("leo_batch_project", "leo_batch_key"):  # up to eight rows a pass, and every key by itself
        rows = {b["name"]: b["shape"] for b in x["inputs"]}
        passes = rows["latent"][1] if "latent" in rows else math.ceil(rows["x"][0] / 8)
    if x["kernel"] == "leo_native_head":  # a tile of 32 rows a pass
        passes = math.ceil(x["outputs"][0]["shape"][0] / 32)
    return passes * sum(b["bytes"] for b in bound)


def kv_read(x, bound):
    """Bytes of cache rows that the kernel reads, of the `bound` ones."""
    ins, outs = ({b["name"]: b for b in x[k]} for k in ("inputs", "outputs"))
    if x["kernel"] == "leo_index_ragged_cand":  # every row reads its own candidates
        return math.prod(ins["candidates"]["shape"]) * ins["k0"]["shape"][-1]
    if x["kernel"] == "leo_batch_gather":  # the selected rows
        return outs["pooled"]["bytes"]
    if x["kernel"] == "leo_batch_window":  # the windows of all streams; the rest of the block is this call's rows
        return outs["block"]["bytes"] - ins["rows"]["bytes"]
    if x["kernel"] in ("leo_batch_row", "leo_batch_key"):  # the rows that the next buffers miss
        new, all_ = (ins | outs)["latent"]["shape"][1], outs["update"]["shape"][1]
        return outs["update"]["bytes"] * (all_ - new) / all_
    return bound


def multiply_adds(x):
    """Of the products whose size follows from the shapes; None for any other kernel."""
    size = lambda b: math.prod(b["shape"])
    out = {b["name"]: b for b in x["outputs"]}
    ins, outs, k = {b["name"]: b for b in x["inputs"]}, sum(size(b) for b in x["outputs"]), x["kernel"]
    width = lambda name, axis, per: ins[name]["shape"][axis] * per
    if k == "leo_batch_project":
        return size(ins["x"]) * ins["wkv"]["shape"][0] * (1 if one_product(x) else 2)
    if k == "leo_batch_key":
        return size(ins["wk"]) * ins["latent"]["shape"][1]
    if one_product(x):
        outs = size(out["ya"])
    if k in ("leo_native_woa", "leo_native_shared_up"):  # codes for whole tiles, of which the block fills n rows; the scales are no products
        outs = x["n"] * out["y"]["shape"][-1] * (2 if "_up" in k else 1)  # w1 and w3
    if k in (*NATIVE, "leo_native_head") or k.startswith(("leo_tile_", "v41_decode_gemv_", "v41_decode_wqb_", "v41_decode_woa", "mlx_quantized_matmul", "mlx_einsum", "v41_mxfp8_gemv_", "leo_head_rows")):
        weight = next(b for b in x["inputs"] if kind_of(x, b) == "W" and len(b["shape"]) >= 2)
        return outs * weight["shape"][-1] * (4 if weight["dtype"] == "U32" else 1)
    if k == "mlx_gemv":
        return outs * ins["in1"]["shape"][-1]
    if k == "v41_decode_moe_gate":
        return size(ins["w"]) * ins["x"]["shape"][0]
    if k.startswith("v41_decode_mix_partial"):
        return size(ins["fn"]) * ins["res_all"]["shape"][0]
    if k.startswith("v41_decode_hc_post") and "comb_all" in ins:
        return outs * (1 + ins["post_all"]["shape"][1])  # each output channel: the sublayer's and every residual channel
    if k in ("leo_vmq_scores", "leo_vmq_pv"):  # one per score and head element; a packed row holds 32 values in 33 bytes
        return size(out.get("S_all") or ins["S_all"]) * (ins["w0"]["shape"][-1] * 32 // 33)
    if k == "mlx_sdpa":  # scores, then values
        return 2 * size(ins["in0"]) * ins["in1"]["shape"][-2]
    if k in TENSOR:
        return outs * math.prod(ins["q"]["shape"][-2:])
    if k == "leo_moe_grouped_up":
        return outs * width("w1", 2, 8) * 2
    if k.startswith("leo_moe_grouped_shared_up"):
        return outs * width("sw1", 1, 4) * 2
    if k == "leo_moe_grouped_down":
        return outs * width("w2", 2, 8)
    if k.startswith("leo_moe_grouped_shared_down"):
        return outs * width("sw2", 1, 4)
    return None


def static(path):
    run, tables = Batch(path), []
    for block, census in run.by_block["census"].items():
        by_ord, ran = {x["ord"]: x for x in census}, traced(run, block)
        parts = [(name, [x for x in census if x["layer"] == n and not x["stage"]]) for name, n in PARTS] if block[0] in TRUNKS else []
        stages = dict.fromkeys((x["stage"], x["part"]) for x in census if x["stage"])
        firsts = {s: p for s, p in reversed(stages)}  # one part of each stage stands for all
        parts += [(f"{s} {p}", [x for x in census if (x["stage"], x["part"]) == (s, p)]) for s, p in stages if firsts[s] == p]
        for name, rows in parts:
            mine = {x["ord"] for x in rows if x["kernel"] != "native"}
            above = {}
            for x in rows:  # in graph order, so what a call needs is already known
                near = [i for i in x["after"] if i in mine]
                above[x["ord"]] = set(near).union(*(above[i] for i in near))
            out = []
            for x in rows:
                if x["kernel"] == "native":
                    continue
                shape = lambda b: f"{b['name']} {SHORT.get(b['dtype'], b['dtype'])}[{','.join(map(str, b['shape']))}]"
                needs = [f"{i}" if i in mine else f"{by_ord[i]['op']} (layer {by_ord[i]['layer']})" for i in x["after"]]
                beside = [str(i) for i in sorted(mine) if i != x["ord"] and i not in above[x["ord"]] and x["ord"] not in above[i]]
                read = Counter()
                for b in x["inputs"]:
                    read[kind_of(x, b)] += b["bytes"]
                macs, e = multiply_adds(x), ran.get(x["ord"])
                unit = "tensor unit" if x["kernel"] in TENSOR or e and "nax" in e["op"] else "SIMD" if e else None
                read["W"] = weights_read(run, block, x)
                read["KV"] = kv_read(x, read["KV"])
                out.append({"ord": x["ord"], "op": x["op"], "kernel": x["kernel"], "grid": "×".join(map(str, x["grid"])) if x["grid"][0] else "MLX's",
                            "tg": "×".join(map(str, x["threadgroup"])) if x["grid"][0] else "MLX's", "in": "; ".join(map(shape, x["inputs"])),
                            "out": "; ".join(map(shape, x["outputs"])), "needs": ", ".join(needs) or "—", "beside": ", ".join(beside) or "—",
                            "natives": "; ".join(f"{g['key'].split('#')[-1]}: " + ", ".join(f"{k} ×{v[0]}" for k, v in g["ops"].items()) for g in x["groups"]) or "—",
                            **{k: read[k] / 1e6 for k in ("W", "A", "KV")}, "written": sum(b["bytes"] for b in x["outputs"]) / 1e6,
                            "macs": macs and macs / 1e6, "unit": unit, "barrier": e and ("yes" if e["aux"] else "no"), "tag": "logical"})
            mb = lambda x: num(x, 3)
            tables.append(table(f"{run.label(block)}: {name}", [
                ("ord", "#", str), ("op", "Operator", str), ("kernel", "Kernel or primitive", str), ("grid", "Grid", str), ("tg", "Group", str), ("in", "Inputs", str),
                ("out", "Outputs", str), ("natives", "MLX primitives before it", str), ("needs", "Needs", str), ("barrier", "Barrier before", str), ("beside", "May run beside", str), ("W", "weights read MB", mb),
                ("A", "activations MB", mb), ("KV", "KV MB", mb), ("written", "written MB", mb), ("macs", "M multiply-adds", num), ("unit", "Unit", str)], out))
        tables += encoded(run, block)
    return dict(report="static", title="What a batched call dispatches", run=run.path, notes=[
        "In build order. Bytes are logical, not measured traffic: weights once per pass of the kernel, of the routed experts only those that the pass's routes "
        "take, activations and KV once as bound, of candidate keys and of a verify's source layers only the rows that are read. Needs: data dependencies, through MLX primitives and over layers; what an earlier call computed has none. May run "
        "beside: neither needs the other, within the part. Multiply-adds of the grouped MoE count the routes, not padding; those of attention and index scores all slots "
        "that the call has room for. `—`: element-wise work, a sum, a selection.",
        "Barrier and unit are those of the dispatch that MLX encoded for the call in one traced pass on rank 0 (`—`: several dispatches, or none, stand for the call). "
        "Chunks of one operator are matched in encoding order. The `as encoded` tables hold everything, MLX's own dispatches included."], tables=tables)


def encoded(run, block):
    """The layers as MLX encoded them once: order, barriers and where buffers ended."""
    rows = run.dispatches[0]
    times = [e["start_ns"] for e in rows]
    a, b = run.encoded(run.reference(block)[0][1])[0]
    mine = rows[bisect_left(times, a):bisect_left(times, b)]
    if block[0] == "draft":
        return [encoded_table(f"{run.label(block)}: the whole pass, as encoded", mine, mine)]
    layers, at = [], 0
    for i, e in enumerate(mine):
        if "hc_post" in e["op"]:
            layers.append(mine[at:i + 1])
            at = i + 1
    layers.append(mine[at:])
    if len(layers) != 41:
        return []
    return [encoded_table(f"{run.label(block)}: {name}, as encoded", layers[n], mine) for name, n in PARTS[1:]]


def encoded_table(title, rows, whole):
    after = {id(x): y for x, y in zip(whole, whole[1:])}
    return table(title, [("i", "#", str), ("kernel", "Pipeline", str), ("grid", "Grid", str), ("tg", "Group", str), ("barrier", "Barrier before", str),
                         ("end", "Buffer ends after", str)], [
        {"i": i, "kernel": ops.brief_name(e["op"]), "grid": "×".join(map(str, e["grid"])), "tg": "×".join(map(str, e["tg"])), "barrier": "yes" if e["aux"] else "",
         "end": "yes" if id(e) in after and after[id(e)]["id"] != e["id"] else "", "tag": "direct"} for i, e in enumerate(rows)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ops", "static"):
        p = sub.add_parser(name)
        p.add_argument("path", metavar="RUN_DIR")
        p.add_argument("--json", action="store_true")
        if name == "ops":
            p.add_argument("--cpu", nargs=2, metavar=("HOST_A", "HOST_B"), help="each Mac's output of `top -l N -s 1 -n 60 -o cpu -stats pid,command,cpu` over the launch")
            p.add_argument("--core-count", type=int, help="the cores of each Mac that ran the launch, which `top` does not state (default: this one's)")
            p.add_argument("--cores", type=float, help="the CPU limit that a launch was run under, where it is not today's")
            p.add_argument("--force", action="store_true", help="print the effects of a refused launch")
    a = vars(ap.parse_args())
    cmd, as_json = a.pop("cmd"), a.pop("json")
    rep = {"ops": batch, "static": static}[cmd](**a)
    print(json.dumps(ops.plain(rep), ensure_ascii=False) if as_json else ops.markdown(rep), end="\n" if as_json else "")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as e:
        sys.exit(f"batch-ops-report: {type(e).__name__ + ': ' if isinstance(e, KeyError) else ''}{e}")
