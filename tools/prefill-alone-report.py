#!/usr/bin/env python3
"""Tables of `leo-rank probe prefill-alone` (docs/ops.md), from one run on one Mac.

  tools/prefill-alone-report.py FILE.jsonl [--json]

A time is the GPU time of a repetition's own compute encoder (in the ladder: of all of them, with the gaps between). The
first repetition of every evaluation is left out (it follows the lead-in). A fixed arithmetic workload runs before and
after every repetition; a repetition counts only if both are within 5 % of that workload's median over the part, so that
the GPU's clock was the usual one. "kept" is the share that counted. `null` is an encoder with nothing in it; it is in
every time and is not subtracted. The unit of the intervals is a block (two rounds, the second in the reverse order); they
are 95 % and simultaneous over a table, from decode-ops-report.py.

Tags: probe (production's kernel, alone, on the inputs the record names), control (a kernel or an operand that serving
does not use). Bytes are logical, never DRAM traffic. GB = 1e9 bytes.
"""
import argparse
import importlib.util
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("decode_ops_report", Path(__file__).resolve().parent / "decode-ops-report.py")
base = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(base)
table, est, num = base.table, base.est, base.num

# How far the clock workload may be from its median beside a repetition that counts.
STEADY = 0.05


def repetitions(sample):
    """[(µs, clock before, clock after)] without the first."""
    us = sample["us"]
    return [(us[2 * j + 1], us[2 * j], us[2 * j + 2]) for j in range(1, sample["k"])]


class Case:
    def __init__(self, row, clock):
        self.row, self.key, self.tag = row, row["case"], row["tag"]
        blocks, self.total, steady = defaultdict(list), 0, lambda c: abs(c / clock - 1) <= STEADY
        for s in row["samples"]:
            for us, before, after in repetitions(s):
                self.total += 1
                if steady(before) and steady(after):
                    blocks[s["block"]].append(us)
        self.blocks = {b: statistics.fmean(v) for b, v in blocks.items()}
        self.counted = sum(map(len, blocks.values()))
        self.kept = self.counted / self.total
        self.us = statistics.fmean(self.blocks.values()) if blocks else None

    def __getitem__(self, k):
        return self.row.get(k)

    def base(self):
        """What every row about one case has."""
        return dict(kept=self.kept, tag=self.tag)


def load(path):
    rows, closing = defaultdict(list), {}
    for row in base.jsonl(path):
        if row["kind"] == "part":
            closing[row["part"]] = row
        else:
            rows[row["part"]].append(row)
    missing = set(rows) - set(closing)
    if missing or not closing:
        raise ValueError(f"{path}: incomplete run: {', '.join(sorted(missing)) or 'no part finished'}")
    parts, clocks = {}, {}
    for part, rs in rows.items():
        clocks[part] = [c for r in rs for s in r["samples"] for c in s["us"][::2]]
        parts[part] = {r["case"]: Case(r, statistics.median(clocks[part])) for r in rs}
        if len(parts[part]) != len(rs):
            raise ValueError(f"{path}: {part}: a case is recorded twice")
    return parts, closing, clocks


def contrast(*terms):
    """Σ sign × case over the blocks that all of them have."""
    common = set.intersection(*(set(c.blocks) for _, c in terms))
    return {b: sum(sign * c.blocks[b] for sign, c in terms) for b in sorted(common)}


def absolute(e):
    return dict(e, absolute=True) if e else None


def gbs(amount, us):
    return amount / us / 1e3 if amount and us and us > 0 else None


def times(cases):
    """{case key: its time with an interval, or None when nothing counted}, over one table."""
    got = base.intervals({c.key: c.blocks for c in cases})
    return {c.key: absolute(got.get(c.key)) for c in cases}


def share(x):
    return f"{x:.0%}"


KEPT = ("kept", "kept", share)


def rate(x):
    return num(x, 0)


def mb(b):
    return f"{b / 1e6:.3g}"


US, US3 = est, lambda e: est(e, 1)


def ladder(cases):
    launches, series, rows = {}, {}, []
    for c in cases.values():
        launches.setdefault(c["launch"], {})[c["work"], c["link"], c["k"]] = c
    # (column, longer or other chain, shorter or reference chain, boundaries between them)
    one, whole = ("empty", "barrier", 1), ("read", "barrier", 1)
    steps = [("dispatch", ("empty", "independent", 8), one, 7),
             ("drain", ("empty", "barrier", 8), ("empty", "independent", 8), 7),
             ("encoder", ("empty", "encoder", 8), ("empty", "barrier", 8), 7),
             ("buffer", ("empty", "buffer", 8), ("empty", "barrier", 8), 7),
             ("pieces", ("read", "barrier", 8), whole, 7),
             ("dependent8", ("empty", "barrier", 8), one, 7), ("dependent4", ("empty", "barrier", 4), one, 3),
             ("pieces4", ("read", "barrier", 4), whole, 3)]
    for name, by in launches.items():
        for what, a, b, n in steps:
            series[name, what] = {k: v / n for k, v in contrast((1, by[a]), (-1, by[b])).items()}
    got = base.intervals(series)
    for name, by in launches.items():
        c = by[one]
        rows.append(dict({what: got.get((name, what)) for what, *_ in steps}, launch=name, tag="control",
                         grid="×".join(map(str, c["grid"])), group="×".join(map(str, c["group"])), one=c.us, whole=by[whole].us,
                         bytes=by[whole]["read_bytes"], kept=min(x.kept for x in by.values())))
    return [table("Boundaries at the prefill's launches, µs each", [
        ("launch", "Kernel @ rows", str), ("grid", "Grid", str), ("group", "Group", str), ("one", "one empty dispatch", num),
        ("dispatch", "one more, independent", US), ("drain", "+ it waits (drain)", US),
        ("encoder", "+ encoder split instead", US), ("buffer", "+ buffer split instead", US), ("bytes", "MB read", mb),
        ("whole", "read in one piece", num), ("pieces", "one more dependent piece, same bytes", US), KEPT], rows,
        "From chains of 8 dispatches, GPU time with the gaps at the splits. Splits: on top of a dispatch behind a barrier. An "
        "empty dispatch still launches the kernel's whole grid. The last column is what cutting equal work costs; it has the "
        "launch and the drain in it."),
        table("Is a chain linear?", [("launch", "Kernel @ rows", str), ("dependent4", "dependent, by 4", US),
                                     ("dependent8", "by 8", US), ("pieces4", "pieces, by 4", US), ("pieces", "by 8", US)], rows)]


def transit(cases):
    sizes = sorted({c["bytes"] for c in cases.values() if c["bytes"]})
    series, rows = {}, []
    for size in sizes:
        c = {k: cases[f"{size}/{k}"] for k in ("w0r0", "w0r1", "w1r0", "w1r1")}
        series[size, "write"] = contrast((1, c["w1r0"]), (-1, c["w0r0"]))
        series[size, "read"] = contrast((1, c["w1r1"]), (-1, c["w1r0"]))
        series[size, "cold"] = contrast((1, c["w0r1"]), (-1, c["w0r0"]))
        series[size, "joint"] = contrast((1, c["w1r1"]), (-1, c["w0r0"]))
    got = base.intervals(series)
    for size in sizes:
        four = [cases[f"{size}/{k}"] for k in ("w0r0", "w0r1", "w1r0", "w1r1")]
        e = {k: got.get((size, k)) for k in ("write", "read", "cold", "joint")}
        rows.append(dict(e, bytes=size, names="; ".join(four[0]["names"]), tag="control", none=four[0].us,
                         kept=min(c.kept for c in four),
                         rate=gbs(2 * size, e["joint"] and e["joint"]["mean"])))
    return [table("Transit of an intermediate, µs", [
        ("bytes", "MB", mb), ("names", "Which", str), ("none", "neither", num), ("write", "write", US),
        ("read", "read what was just written", US), ("cold", "read an older copy", US), ("joint", "write and read", US),
        ("rate", "GB/s, both ways", rate), KEPT], rows,
        "Differences between a producer and a consumer that store and load X and the same two that only compute it. The "
        "columns are not to be added across edges; \"write and read\" is measured, not summed.")]


def roofs(cases):
    groups = defaultdict(list)
    for c in cases.values():
        if c["op"]:
            groups[c["what"], c["op"], c["bytes"]].append(c)
    rows = []
    for k, v in groups.items():
        got = times(v)
        ranked = sorted((c for c in v if c.us), key=lambda c: c.us)
        mine = [dict(c.base(), what=k[0], op=k[1], bytes=k[2], launch=f"{c['threads']} / {c['group']} {c['order']}", us=got[c.key],
                     rate=gbs(c["read_bytes"] + c["write_bytes"], c.us)) for c in ranked]
        rows.append(dict(mine[0], slow=mine[-1]["rate"]) if mine else dict(v[0].base(), what=k[0], op=k[1], bytes=k[2]))
    cols = [("what", "Source", str), ("op", "Operation", str), ("bytes", "MB", mb), ("launch", "Threads / group, order", str),
            ("us", "µs", US), ("rate", "GB/s", rate), KEPT]
    return [table("Roofs, the fastest launch", cols + [("slow", "slowest launch GB/s", rate)], rows,
                 "A copy counts its read and its write. The fastest of 12 launches is picked from the same samples, so it is "
                 "slightly optimistic.")]


def multiply(cases):
    pairs = [(c, cases[c.key.replace("/bf16", "/mxfp8")]) for c in cases.values() if c["form"] == "bf16"]
    got = times([c for p in pairs for c in p])
    saved = base.intervals({b.key: contrast((1, m), (-1, b)) for b, m in pairs})
    rows = []
    for b, m in pairs:
        v = b["against_mxfp8"]
        differ, values = sum(x["differ"] for x in v), sum(x["values"] for x in v)
        verdict = "equal bytes" if not differ else f"{differ} of {values} differ, rel L2 {max(x['rel_l2'] for x in v):.1e}"
        rows.append(dict(group=b["group"], rows=b["rows"], mxfp8=got[m.key], bf16=got[b.key],
                         saved=saved.get(b.key), ratio=b.us / m.us if b.us and m.us else None, kept=min(b.kept, m.kept),
                         rate=gbs(m["flops"], m.us), bf16_rate=gbs(b["flops"], b.us),
                         verdict=verdict, pipeline=", ".join(sorted(set(map(base.brief_name, m["pipelines"])))),
                         tag="control"))
    return [table("Dense MXFP8 projections beside the same weights in bf16", [
        ("group", "Projections", str), ("rows", "Rows", str), ("mxfp8", "MXFP8 µs", US3), ("bf16", "bf16 µs", US3),
        ("saved", "MXFP8 − bf16 µs", US3), ("ratio", "bf16 / MXFP8", num), ("rate", "MXFP8 GFLOP/s", rate),
        ("bf16_rate", "bf16 GFLOP/s", rate), KEPT, ("verdict", "bf16 output", str), ("pipeline", "MXFP8 pipeline", str)],
        [dict(r, rows=str(r["rows"])) for r in rows],
        "Real weights, random activations. Only the MXFP8 column runs production's kernel.")]


def rates(cases):
    todo = [c for c in cases.values() if c["flops"]]
    got = times(todo)
    rows = [dict(c.base(), type=c["kind_of"], shape=f"{c['rows']}×{c['k']}×{c['n']}", us=got[c.key],
                 rate=gbs(c["flops"], c.us), pipeline=", ".join(sorted(set(map(base.brief_name, c["pipelines"]))))) for c in todo]
    return [table("Arithmetic ceilings", [("type", "Type", str), ("shape", "Rows × in × out", str),
                                   ("us", "µs", US3), ("rate", "GFLOP/s", rate), KEPT, ("pipeline", "Pipeline", str)], rows,
                  "Both operands are small ordinary buffers, used again and again. \"nax\" in the pipeline: the tensor unit; else "
                  "SIMD. A ceiling only of a kernel with the same pipeline.")]


def experts(cases):
    todo = [c for c in cases.values() if c["op"]]
    got = times(todo)
    rows, ladders = [], defaultdict(dict)
    for c in todo:
        active = statistics.fmean(c["active"])
        t64, t16 = (statistics.fmean(c[k]) for k in ("tiles64", "tiles16"))
        rows.append(dict(c.base(), op=c["op"], rows=str(c["rows"]), us=got[c.key], active=active, per64=t64 / active,
                         per16=t16 / active, tiles64=t64, tiles16=t16, plan=c["plan"], routes=c["routes"],
                         rate=gbs(active * c["expert_bytes"], c.us)))
        if c.us:
            ladders[c["op"]][c["rows"]] = c
    fits, series = [], {}
    for op, by in ladders.items():
        xs = sorted(by)
        common = set.intersection(*(set(by[x].blocks) for x in xs))
        if len(xs) < 2 or not common:
            continue
        lines = {b: base.fit(xs, [by[x].blocks[b] for x in xs]) for b in sorted(common)}
        series[op, "a"] = {b: y for b, (_, y) in lines.items()}
        series[op, "b"] = {b: s * 1000 for b, (s, _) in lines.items()}
        s, y = base.fit(xs, [by[x].us for x in xs])
        fits.append(dict(op=op, off=max((abs(by[x].us - y - s * x) / by[x].us for x in xs)), rows=", ".join(map(str, xs)),
                         tag="probe"))
    line = base.intervals(series)
    for f in fits:
        f.update(a=line[f["op"], "a"], b=line[f["op"], "b"])
    return [table("Routed experts, µs per layer", [
        ("op", "Kernel", str), ("rows", "Rows", str), ("us", "µs", US3), ("active", "active experts", num),
        ("per64", "64-row tiles per active", num), ("per16", "16-row tiles per active", num), ("tiles64", "Σ⌈n/64⌉", rate),
        ("tiles16", "Σ⌈n/16⌉", rate), ("rate", "GB/s of active weights", rate), KEPT, ("plan", "Plan", str),
        ("routes", "Routes", str)], rows, "Real weights, random activations; means over the layers."),
        table("Routed experts, a + b · rows", [("op", "Kernel", str), ("rows", "Rows", str), ("a", "a µs", US3),
                                               ("b", "b µs per 1,000 rows", US3), ("off", "largest miss / time", num)], fits,
              "Least squares per block. A miss that is large says the time is not linear in rows.")]


def alone(cases, title, context):
    todo = [c for c in cases.values() if c["op"]]
    got = times(todo)
    rows = []
    for c in todo:
        moved = c["read_bytes"] + (c["write_bytes"] or 0)
        rows.append(dict(c.base(), op=(f"L{c['layer']} " if c["layer"] is not None else "") + c["op"], rows=str(c["rows"] or "—"),
                         context=str(c["context"]) if c["context"] is not None else "—", keys=str(c["keys"] or "—"),
                         ratio=str(c["ratio"] or "—"), us=got[c.key], dispatches=len(c["pipelines"]),
                         calls=c["calls"], chunk=c.us and c.us * (c["calls"] or 1), bytes=moved, rate=gbs(moved, c.us)))
    more = [("context", "Cached", str), ("ratio", "Ratio", str), ("keys", "Keys", str)] if context else []
    per_chunk = [("calls", "calls per chunk", str), ("chunk", "µs per chunk and rank", rate)] if context else []
    return [table(title, [("op", "Operator", str), ("rows", "Rows", str), *more, ("us", "µs", US),
                          ("dispatches", "Dispatches", lambda n: str(n)),
                          *[(k, h, (lambda n: str(n)) if k == "calls" else f) for k, h, f in per_chunk],
                          ("bytes", "MB bound", mb), ("rate", "GB/s", rate), KEPT], rows,
                  "Production's kernels on random activations. Bytes: every operand" + (" (outputs left out)" if context else " and output")
                  + ", counted once.")]


PARTS = dict(
    ladder=ladder, transit=transit, roofs=roofs, multiply=multiply, rates=rates, experts=experts,
    glue=lambda cases: alone(cases, "Operators between the large products", False),
    index=lambda cases: alone(cases, "Attention and index selection by context", True))


def report(path):
    parts, closing, clocks = load(path)
    notes, tables = ["One Mac, one process, nothing beside the case on the GPU: time alone, not the cost in place."], []
    for name, c in closing.items():
        cases = parts[name]
        null, ticks = cases.pop("null"), clocks[name]
        counted, total = (sum(getattr(x, k) for x in cases.values()) for k in ("counted", "total"))
        thin = [x.key for x in cases.values() if x.kept < 0.5]
        notes.append(f"{name}: {c['blocks']} blocks of {c['cases']} cases, {c['seconds']:.0f} s, peak {c['peak_bytes'] / 1e9:.1f} GB, "
                     f"routes {c['routes']}, null {num(null.us)} µs; clock workload median {statistics.median(ticks):.1f} µs, p5 – p95 "
                     f"{base.quantile(ticks, 0.05):.1f} – {base.quantile(ticks, 0.95):.1f}; dropped {total - counted} of {total} repetitions"
                     + (f"; under half kept in {len(thin)} cases" if thin else ""))
        tables += PARTS[name](cases)
    return dict(report="prefill-alone", title="Prefill operators alone", run=str(path), notes=notes, tables=tables)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", metavar="FILE")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rep = report(a.path)
    print(json.dumps(base.plain(rep), ensure_ascii=False) if a.json else base.markdown(rep), end="\n" if a.json else "")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as e:
        sys.exit(f"prefill-alone-report: {type(e).__name__ + ': ' if isinstance(e, KeyError) else ''}{e}")
