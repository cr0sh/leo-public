#!/usr/bin/env python3
"""Build `leo-rank probe moe` route sets (`<name>.bin`) from recorded per-row routes (`routes.jsonl`).

A set is little-endian u16 expert ids `[samples, layers, rows, topk]`; the rows come from the name:
  b<N>      N independent decode rows: one row each of N different prompts' plain decode traces at one
            common step.
  v<S>x<K>  S sequences of K adjacent verify rows: one actual verify block of exactly K rows from each of S
            different prompts, at the same ordinal among their K-row blocks (S = 1: one prompt's block).
            Where the traces hold no verify block of K rows (a block is at most the draft depth + 1 rows),
            the K rows are K adjacent rows of a plain decode trace instead, and the report says so.
Sample rows are in sequence order, each sequence's rows in block order, each row's experts in slot order (the
probe injects the slot order as gate scores).

The report compares each set's mean distinct experts per layer with the verify-traffic measurement of
docs/dspark.md section 13 (distinct experts for R = 1..8 adjacent rows of one sequence, d5): a set built from
traces recorded before the sampled head or with other text can be off, and the tool says so (`--tolerance`).
The 2026-12-13 traces keep per-expert counts only, no per-row routes, so they serve for this check, not as input.

  tools/route-sets.py <run dir>/rank0/routes.jsonl[:TAG]... --out <data>/routes/<name> \
      --sets v1x2,v1x3,v1x4,v1x5,v1x6,v1x8,v2x2,v2x3,v2x4,v3x2,v4x2,b2,b3,b4,b5,b6,b8
"""

from __future__ import annotations

import argparse
import array
import importlib.util
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Sequence

_spec = importlib.util.spec_from_file_location(
    "route_overlap", Path(__file__).with_name("route-overlap.py")
)
ro = importlib.util.module_from_spec(_spec)
sys.modules["route_overlap"] = ro
_spec.loader.exec_module(ro)

# Mean distinct experts per layer of R adjacent rows of one sequence (docs/dspark.md section 13, d5 code, 2026-12-13:
# 6 for the first row, then the unique-pass marginal MB per added row over 9.4 MB per expert).
SECTION13_DISTINCT = {1: 6.0, 2: 10.0, 3: 14.0, 4: 17.2, 5: 20.5, 6: 23.2, 7: 26.0, 8: 28.6}

# (trace, first row) of each row group of a sample, in sample order.
Pick = tuple["ro.RouteTrace", int]


def parse_name(name: str) -> tuple[str, int, int]:
    """`b<N>` -> ("b", N, 1); `v<S>x<K>` -> ("v", S, K)."""
    m = re.fullmatch(r"b([1-9][0-9]*)", name)
    if m:
        return "b", int(m.group(1)), 1
    m = re.fullmatch(r"v([1-9][0-9]*)x([1-9][0-9]*)", name)
    if m:
        return "v", int(m.group(1)), int(m.group(2))
    raise ValueError(f"route set {name}: want b<N> or v<S>x<K>")


def exact_blocks(t: "ro.RouteTrace", k: int) -> list[int]:
    """First rows of the verify blocks of exactly k rows of a verify trace."""
    if t.kind != "verify":
        return []
    return [start for start, rows, _ in ro.verify_blocks_of(t) if rows == k]


def draw(
    traces: Sequence["ro.RouteTrace"], kind: str, s: int, k: int, samples: int, seed: int
) -> tuple[list[list[Pick]], str]:
    """Up to `samples` distinct samples of the set; each is a list of s (trace, first row) groups of k rows.
    Returns them with the source ("verify blocks" or "decode windows")."""
    rng = random.Random(f"{seed}:{kind}{s}x{k}")
    decode = [t for t in traces if t.kind == "decode"]
    if kind == "b":
        # one common step across s different prompts
        eligible = [t for t in decode if t.total_rows >= 1]
        if len(eligible) < s:
            raise ValueError(f"b{s}: {len(eligible)} decode traces, want {s}")
        out, seen = [], set()
        for _ in range(samples * 20):
            if len(out) == samples:
                break
            chosen = rng.sample(eligible, s)
            step = rng.randrange(min(t.total_rows for t in chosen))
            key = (tuple(id(t) for t in chosen), step)
            if key not in seen:
                seen.add(key)
                out.append([(t, step) for t in chosen])
        return out, "decode rows"

    blocks = {id(t): exact_blocks(t, k) for t in traces}
    eligible = [t for t in traces if blocks[id(t)]]
    source = "verify blocks"
    if len(eligible) < s:
        # no verify blocks of k rows: k adjacent rows of a decode trace
        eligible = [t for t in decode if t.total_rows >= k]
        blocks = {id(t): list(range(t.total_rows - k + 1)) for t in eligible}
        source = "decode windows"
    if len(eligible) < s:
        raise ValueError(f"v{s}x{k}: {len(eligible)} traces with {k} adjacent rows, want {s}")
    if s == 1:
        every = [(t, b) for t in eligible for b in blocks[id(t)]]
        rng.shuffle(every)
        return [[p] for p in every[:samples]], source
    out, seen = [], set()
    for _ in range(samples * 20):
        if len(out) == samples:
            break
        chosen = rng.sample(eligible, s)
        # the same ordinal among each prompt's blocks (aligned steps); the shortest list bounds it
        j = rng.randrange(min(len(blocks[id(t)]) for t in chosen))
        key = (tuple(id(t) for t in chosen), j)
        if key not in seen:
            seen.add(key)
            out.append([(t, blocks[id(t)][j]) for t in chosen])
    return out, source


def sample_ids(sample: list[Pick], k: int, n_layers: int, topk: int) -> array.array:
    """One sample as u16 [layers, rows, topk]."""
    out = array.array("H")
    for layer in range(n_layers):
        for t, start in sample:
            for dt in range(k):
                out.extend(t.row_layer_slice(start + dt, layer))
    return out


def mean_distinct(samples: list[array.array], rows: int, n_layers: int, topk: int) -> float:
    total = 0
    for ids in samples:
        for layer in range(n_layers):
            o = layer * rows * topk
            total += len(set(ids[o : o + rows * topk]))
    return total / (len(samples) * n_layers)


def write_set(path: Path, samples: list[array.array]) -> None:
    out = array.array("H")
    for ids in samples:
        out.extend(ids)
    if sys.byteorder != "little":
        out.byteswap()
    path.write_bytes(out.tobytes())


def build(
    traces: Sequence["ro.RouteTrace"], names: Sequence[str], out_dir: Path, samples: int, seed: int,
    tolerance: float,
) -> list[dict]:
    n_layers, topk = traces[0].n_layers, traces[0].topk
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_report = []
    for name in names:
        kind, s, k = parse_name(name)
        picks, source = draw(traces, kind, s, k, samples, seed)
        if not picks:
            raise ValueError(f"{name}: no samples")
        rows = s if kind == "b" else s * k
        data = [sample_ids(p, 1 if kind == "b" else k, n_layers, topk) for p in picks]
        write_set(out_dir / f"{name}.bin", data)
        u = mean_distinct(data, rows, n_layers, topk)
        # the section 13 figure is for the rows of one sequence: the representativeness check
        # applies to the one-sequence sets only
        want = SECTION13_DISTINCT.get(k) if kind == "v" and s == 1 else None
        rows_report.append(
            {
                "set": name,
                "rows": rows,
                "samples": len(picks),
                "source": source,
                "distinct": u,
                "section13": want,
                "off": None if want is None else (u - want) / want,
                "far": want is not None and abs(u - want) / want > tolerance,
            }
        )
    return rows_report


def format_report(rep: Sequence[dict], tolerance: float) -> str:
    lines = [
        f"{'set':<8} {'rows':>4} {'samples':>7}  {'distinct':>8}  {'section 13':>10}  {'off':>7}  source"
    ]
    for r in rep:
        want = "-" if r["section13"] is None else f"{r['section13']:.1f}"
        off = "-" if r["off"] is None else f"{100 * r['off']:+.1f}%"
        far = f"  FAR (> {100 * tolerance:.0f}%)" if r["far"] else ""
        lines.append(
            f"{r['set']:<8} {r['rows']:>4} {r['samples']:>7}  {r['distinct']:>8.2f}  {want:>10}  {off:>7}  "
            f"{r['source']}{far}"
        )
    return "\n".join(lines)


def run_self_test() -> None:
    n_layers, topk = 3, 6

    def trace(pid: str, kind: str, steps: list[int], first: int) -> "ro.RouteTrace":
        # row i of the trace uses experts first+i .. first+i+5 in every layer (rows overlap by 5)
        ids = array.array("H")
        for i in range(sum(steps)):
            for _ in range(n_layers):
                ids.extend(first + i + e for e in range(topk))
        return ro.RouteTrace(
            prompt_id=pid, set_name="s", config="c", rank=0, kind=kind, n_layers=n_layers, topk=topk,
            steps=[ro.StepMeta(rows=r, accepted=None) for r in steps], ids=ids,
        )

    assert parse_name("b4") == ("b", 4, 1) and parse_name("v2x3") == ("v", 2, 3)
    for bad in ("b0", "v2", "x", "v0x2", "c4"):
        try:
            parse_name(bad)
            raise AssertionError(bad)
        except ValueError:
            pass

    traces = [trace(f"v{i}", "verify", [1, 3, 3, 2, 3], 100 * i) for i in range(4)] + [
        trace(f"d{i}", "decode", [1] * 12, 1000 + 50 * i) for i in range(4)
    ]
    assert exact_blocks(traces[0], 3) == [1, 4, 9] and exact_blocks(traces[0], 4) == []
    assert exact_blocks(traces[4], 3) == []

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        names = ["v1x3", "v2x3", "v3x2", "v1x8", "b4"]
        rep = build(traces, names, out, samples=8, seed=1, tolerance=0.15)
        again = build(traces, names, out / "again", samples=8, seed=1, tolerance=0.15)
        by = {r["set"]: r for r in rep}
        for n in names:
            assert (out / f"{n}.bin").read_bytes() == (out / "again" / f"{n}.bin").read_bytes(), n
        # layout: u16 LE [samples, layers, rows, topk]
        raw = (out / "v1x3.bin").read_bytes()
        rows = 3
        assert len(raw) == by["v1x3"]["samples"] * n_layers * rows * topk * 2
        assert by["v1x3"]["samples"] == 8 and by["v1x3"]["source"] == "verify blocks"
        first = [int.from_bytes(raw[i : i + 2], "little") for i in range(0, rows * topk * 2, 2)]
        # three adjacent rows of one trace: row r+1's experts are row r's shifted by one
        for r in range(rows):
            assert first[r * topk : (r + 1) * topk] == [first[0] + r + e for e in range(topk)]
        # three adjacent rows of overlap-5 experts: 8 distinct per layer
        assert abs(by["v1x3"]["distinct"] - 8.0) < 1e-9 and by["v1x3"]["section13"] == 14.0
        assert by["v1x3"]["far"], "8 distinct against 14 is far"
        # two sequences of disjoint experts: 2 x 8 distinct; the same sample has rows of two prompts
        assert abs(by["v2x3"]["distinct"] - 16.0) < 1e-9 and by["v2x3"]["rows"] == 6
        assert by["v2x3"]["section13"] is None
        assert abs(by["v3x2"]["distinct"] - 3 * 7) < 1e-9
        # no 8-row verify block: decode windows of 8 adjacent rows (13 distinct)
        assert by["v1x8"]["source"] == "decode windows"
        assert abs(by["v1x8"]["distinct"] - 13.0) < 1e-9
        # b4: one row each of 4 decode prompts, disjoint experts
        assert abs(by["b4"]["distinct"] - 24.0) < 1e-9 and by["b4"]["source"] == "decode rows"
        # distinct samples, at most the number available (v1x3: 4 prompts x 3 blocks = 12)
        big = build(traces, ["v1x3"], out / "big", samples=100, seed=2, tolerance=0.15)
        assert big[0]["samples"] == 12
        assert "FAR" in format_report(rep, 0.15)
        try:
            build(traces, ["b9"], out / "x", samples=2, seed=1, tolerance=0.15)
            raise AssertionError("b9 needs 9 decode traces")
        except ValueError:
            pass
        # the probe's reader checks the layout: file size a whole number of samples
        assert len(raw) % (n_layers * rows * topk * 2) == 0

    print("route-sets.py --self-test: OK")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build probe moe route sets from routes.jsonl.")
    ap.add_argument("paths", nargs="*", type=ro.parse_path_arg, help="routes.jsonl files (PATH:TAG as route-overlap.py)")
    ap.add_argument("--out", type=Path, help="the directory to write <name>.bin files to")
    ap.add_argument(
        "--sets",
        default="v1x2,v1x3,v1x4,v1x5,v1x6,v1x8,v2x2,v2x3,v2x4,v3x2,v4x2",
        help="set names, comma separated (b<N>, v<S>x<K>)",
    )
    ap.add_argument("--samples", type=int, default=32, help="samples per set, at most (default 32)")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--tolerance", type=float, default=0.15, help="relative distance from docs/dspark.md section 13")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    if not args.paths or args.out is None:
        ap.error("give routes.jsonl paths and --out, or --self-test")
    traces = ro.load_routes(args.paths)
    rep = build(traces, args.sets.split(","), args.out, args.samples, args.seed, args.tolerance)
    print(format_report(rep, args.tolerance))
    return 1 if any(r["far"] for r in rep) else 0


if __name__ == "__main__":
    raise SystemExit(main())
