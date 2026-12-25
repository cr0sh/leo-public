#!/usr/bin/env python3
"""Report verification MoE traffic from rank-local verify-moe.jsonl files; run --self-test for fixture checks.

Input: a run directory holding rank0/verify-moe.jsonl and rank1/verify-moe.jsonl (written by
`leo-rank serve --verify-moe-trace`), or --rank0/--rank1 files. Schema version 1 (one JSON object per line; kinds
header, call, block, summary; layers inside each block line) is defined with the writer in leo-rank.

Bytes are logical, per rank, from pass counts times the header's expert sizes; they are not measured DRAM traffic and
are never multiplied by streams or ranks. Physical counters are reported `unavailable` unless --counters names a JSON
file `{"status": "measured", "unit": ..., "device": ..., "scope": ..., "bytes_read": ..., "bytes_written": ...}`.
Latency is host wall time at the scope the writer records (a stream's cycle, a call), never per block or layer.
Everything here is observational: strata are not randomized and deltas between them are not causal.
Rows are the unit of "emitted": Σ over verified streams of accepted + 1 (the model's output, not HTTP usage).
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

VERSION = 1
PATHS = ("rows", "tiles", "grouped", "grouped-rows", "grouped-native")
DEFAULT_BYTES = {"up_item": 6_266_880, "down_item": 3_133_440, "expert": 9_400_320}
UNAVAILABLE = {
    "status": "unavailable",
    "bytes_read": None,
    "bytes_written": None,
    "reason": "no external-memory read/write counter is exposed: the device lists only the timestamp MTLCounterSet, "
    "the Instruments GPU counter table lists one non-memory counter, and IOReport/SMC give power, not bytes",
}


def load(path, rank):
    """Parse one rank's file: (header, summary or None, calls, blocks, shape problems). Rejects malformed lines."""
    header, summary, calls, blocks = None, None, [], []
    kinds, partial = [], False
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    last = max((i for i, x in enumerate(lines, 1) if x.strip()), default=0)
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                if n == last:  # a failed write stops the writer: the file may end in a partial line
                    partial = True
                    continue
                raise
            if not isinstance(r, dict) or r.get("kind") not in ("header", "call", "block", "summary"):
                raise ValueError("unknown record")
            if r.get("v") != VERSION:
                raise ValueError("unsupported schema version %r" % r.get("v"))
            if r.get("rank") != rank:
                raise ValueError("record of rank %r in rank %d file" % (r.get("rank"), rank))
            k = r["kind"]
            kinds.append(k)
            if k == "header":
                header = r
            elif k == "summary":
                summary = r
            elif k == "call":
                calls.append(r)
            else:
                validate_block(r)
                blocks.append(r)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            raise ValueError("%s:%d: %s" % (path, n, e)) from e
    shape = ["final line is partial (unparseable): the writer stopped on a failed write"] if partial else []
    if kinds.count("header") != 1 or kinds[:1] != ["header"]:
        shape.append("header missing, repeated or not first")
    if kinds.count("summary") != 1 or kinds[-1:] != ["summary"]:
        shape.append("summary missing, repeated or not last (rank did not stop cleanly)")
    return header, summary, calls, blocks, shape


ZERO_KEYS = ("dropped_calls", "dropped_blocks", "skipped_calls", "budget_calls", "budget_blocks", "after_stop_calls",
             "unread", "failed_blocks", "write_errors")


def integrity(loaded):
    """Reasons the whole file is not a clean, complete capture (empty list: clean). Checked before any filter."""
    header, summary, calls, blocks, shape = loaded
    why = list(shape)
    if summary is not None:
        if summary.get("calls") != len(calls):
            why.append("summary advertises %s calls, file has %d" % (summary.get("calls"), len(calls)))
        if summary.get("blocks") != len(blocks):
            why.append("summary advertises %s blocks, file has %d" % (summary.get("blocks"), len(blocks)))
        for k in ZERO_KEYS:
            if summary.get(k):
                why.append("summary %s=%s" % (k, summary[k]))
        if summary.get("truncated"):
            why.append("summary truncated")
        if summary.get("interrupted"):
            why.append("summary interrupted (a traced step was in flight at stop; a call may be lost)")
        if summary.get("clean") is False:  # absent: an older v1 trace, judged by the other checks
            why.append("writer reports clean=false")
        for k, v in summary.items():
            if v and ("interrupt" in k or "flush" in k):
                why.append("summary %s=%s" % (k, v))
    per_call = Counter(b["call"] for b in blocks)
    streams_per_call = Counter()
    for b in blocks:
        streams_per_call[b["call"]] += len(b["streams"])
    ids = Counter(c["call"] for c in calls)
    if any(v > 1 for v in ids.values()):
        why.append("duplicate call ordinals")
    for c in calls:
        if c.get("ok") is False:
            why.append("call %d failed: %s" % (c["call"], c.get("error")))
        elif per_call[c["call"]] != c.get("blocks"):
            why.append("call %d advertises %s blocks, file has %d" % (c["call"], c.get("blocks"), per_call[c["call"]]))
        elif c.get("verified") != streams_per_call[c["call"]]:
            why.append("call %d verified %s streams, blocks hold a different number" % (c["call"], c.get("verified")))
    if set(per_call) - set(ids):
        why.append("blocks of calls with no call line")
    return why


def select(loaded, mode=None, call_streams=None, exclude_ids=()):
    """The slice of calls kept: by call mode, call size (streams in the call), and without any call that carries a
    request id in exclude_ids (a call's time and batch are shared, so the whole call goes). Returns (slice, info)."""
    header, summary, calls, blocks, shape = loaded
    bad = set(exclude_ids)
    ids_of = defaultdict(set)
    for b in blocks:
        ids_of[b["call"]] |= {s["id"] for s in b["streams"] if s["id"] is not None}
    keep, out_ids = set(), set()
    for c in calls:
        if mode and c["mode"] != mode:
            continue
        if call_streams and c["streams"] not in call_streams:
            continue
        if ids_of[c["call"]] & bad:
            out_ids.add(c["call"])
            continue
        keep.add(c["call"])
    seen = Counter(i for ids in ids_of.values() for i in ids)
    info = {
        "calls_in_file": len(calls),
        "calls_kept": len(keep),
        "calls_excluded_by_id": len(out_ids),
        "blocks_kept": sum(b["call"] in keep for b in blocks),
        "request_ids_in_file": dict(sorted(seen.items())),
        "request_ids_excluded": sorted(bad & set(seen)),
        "filter": {"mode": mode, "call_streams": sorted(call_streams or []), "exclude_ids": sorted(bad)},
    }
    sliced = (header, summary, [c for c in calls if c["call"] in keep], [b for b in blocks if b["call"] in keep], shape)
    return sliced, info


def validate_block(b):
    if b["path"] not in PATHS:
        raise ValueError("bad path %r" % b["path"])
    for k in ("call", "block", "n"):
        if not isinstance(b[k], int) or b[k] < 0:
            raise ValueError("bad %s" % k)
    for ly in b["layers"]:
        if not ly["counts"] or any(not k.isdigit() or not isinstance(v, int) or v < 1 for k, v in ly["counts"].items()):
            raise ValueError("block %d layer %d: bad counts" % (b["block"], ly["l"]))


def passes(path, counts, caps=(2, 4)):
    """(S, U, up, down) pass counts of one histogram: per-slot on rows/tiles, capped work items on the grouped paths."""
    s, u = sum(counts), len(counts)
    if path.startswith("grouped"):
        return s, u, sum(-(-c // caps[0]) for c in counts), sum(-(-c // caps[1]) for c in counts)
    return s, u, s, s


def check_layer(b, ly, caps):
    s, u, up, down = passes(b["path"], list(ly["counts"].values()), caps)
    got = (ly.get("slots"), ly.get("unique"), ly.get("up"), ly.get("down"))
    if got != (s, u, up, down) or s % b["n"]:
        raise ValueError("block %d layer %d: recorded passes %r, recomputed %r" % (b["block"], ly["l"], got, (s, u, up, down)))
    pre = ly.get("prefix")
    if pre and any(len(pre[k]) != b["n"] for k in ("unique", "up", "down")):
        raise ValueError("block %d layer %d: prefix length != n" % (b["block"], ly["l"]))
    return s, u, up, down


def percentile(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def stream_key(s):
    o = s.get("outcome") or {}
    return (s["id"], s["cycle"], s["width"], o.get("accepted"), o.get("emitted"))


def compare_ranks(a, b):
    """Rank 0 vs rank 1: block routes (path, histograms, digest), widths and accepts; times are ignored."""
    ba = {(x["call"], x["block"]): x for x in a[3]}
    bb = {(x["call"], x["block"]): x for x in b[3]}
    diffs = []
    ca = {c["call"]: (c["mode"], c["streams"], c["blocks"]) for c in a[2]}
    cb = {c["call"]: (c["mode"], c["streams"], c["blocks"]) for c in b[2]}
    if ca != cb:
        diffs.append(("call lines differ", sorted(k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k))[:5]))
    for k in sorted(set(ba) | set(bb)):
        x, y = ba.get(k), bb.get(k)
        if x is None or y is None:
            diffs.append(("block on one rank only", k))
        elif (x["path"], x["n"], x.get("digest")) != (y["path"], y["n"], y.get("digest")):
            diffs.append(("block path/rows/digest differ", k))
        elif [(l["l"], l["counts"]) for l in x["layers"]] != [(l["l"], l["counts"]) for l in y["layers"]]:
            diffs.append(("layer routes differ", k))
        elif [stream_key(s) for s in x["streams"]] != [stream_key(s) for s in y["streams"]]:
            diffs.append(("stream widths/accepts differ", k))
    return diffs


def analyse(loaded, expect_layers=None):
    header, summary, calls, blocks, _ = loaded
    caps = (2, 4)
    sizes = dict(DEFAULT_BYTES)
    nl = expect_layers
    if header:
        sizes.update(header["bytes"])
        caps = (header["model"]["caps"]["up"], header["model"]["caps"]["down"])
        nl = nl or header["model"]["layers"]
    nl = nl or max((len(b["layers"]) for b in blocks), default=0)
    upb, downb, exp = sizes["up_item"], sizes["down_item"], sizes["up_item"] + sizes["down_item"]
    problems = Counter()
    seen = Counter((b["call"], b["block"]) for b in blocks)
    problems["duplicate blocks"] = sum(v - 1 for v in seen.values())
    complete = []
    for b in blocks:
        st = b["streams"]
        if [ly["l"] for ly in b["layers"]] != list(range(nl)):
            problems["block with missing layers"] += 1
        elif any(s.get("outcome") is None for s in st):
            problems["block without outcome"] += 1
        elif sum(s["width"] for s in st) != b["n"]:
            problems["width/rows mismatch"] += 1
        elif any(s["outcome"]["emitted"] != s["outcome"]["accepted"] + 1 for s in st):
            problems["emitted != accepted+1"] += 1
        else:
            for ly in b["layers"]:
                check_layer(b, ly, caps)
            complete.append(b)
    problems = {k: v for k, v in problems.items() if v}
    out = {
        "blocks_seen": len(blocks),
        "blocks_complete": len(complete),
        "problems": problems,
        "layers_per_block": nl,
    }
    out["coverage"] = len(complete) / len(blocks) if blocks else None
    emitted = 0
    widths, accepts = Counter(), Counter()
    tot, per_path = Counter(), defaultdict(Counter)
    marginal = defaultdict(lambda: [Counter(), Counter()])  # path -> [bytes by row key, layers having that row]
    by_size = defaultdict(Counter)
    call_size = {c["call"]: c["streams"] for c in calls}
    cyc, call_ms = defaultdict(list), defaultdict(list)
    for b in complete:
        e = sum(s["outcome"]["emitted"] for s in b["streams"])
        emitted += e
        ragged = len({s["width"] for s in b["streams"]}) > 1
        for s in b["streams"]:
            widths[s["width"]] += 1
            accepts[s["outcome"]["accepted"]] += 1
            if s["outcome"].get("ms") is not None:
                cyc[(len(b["streams"]), s["width"], b["path"], "ragged" if ragged else "uniform")].append(s["outcome"]["ms"])
        pc = per_path[b["path"]]
        sz = by_size[call_size.get(b["call"])]
        sz["blocks"] += 1
        sz["emitted"] += e
        pc["blocks"] += 1
        pc["emitted"] += e
        for ly in b["layers"]:
            sl, un, up, down = passes(b["path"], list(ly["counts"].values()), caps)
            actual = up * upb + down * downb
            for k, v in (("actual", actual), ("slot", sl * exp), ("unique", un * exp),
                         ("shared", ly["shared_up"] * sizes["shared_up"] + ly["shared_down"] * sizes["shared_down"])):
                tot[k] += v
                pc[k] += v
                if k != "shared":
                    sz[k] += v
            pre = ly.get("prefix")
            if pre:
                m = marginal[b["path"]]
                for j in range(b["n"]):
                    a0 = (pre["up"][j - 1] * upb + pre["down"][j - 1] * downb) if j else 0
                    m[0][j] += pre["up"][j] * upb + pre["down"][j] * downb - a0
                    m[0][("unique", j)] += (pre["unique"][j] - (pre["unique"][j - 1] if j else 0)) * exp
                    m[1][j] += 1  # only blocks/layers that have row j count in its mean
    for c in calls:
        t = (c.get("times_ms") or {}).get("total")
        if t is not None and c.get("ok", True):
            call_ms[(c["mode"], c["streams"], c["blocks"])].append(t)
    out["emitted"] = emitted
    out["width_hist"] = dict(sorted(widths.items()))
    out["accepted_hist"] = dict(sorted(accepts.items()))
    out["bytes_total"] = {k: tot[k] for k in ("actual", "slot", "unique", "shared")}
    out["bytes_per_emitted"] = {k: (tot[k] / emitted if emitted else None) for k in ("actual", "slot", "unique", "shared")}
    out["per_path"] = {
        p: {
            "blocks": c["blocks"],
            "emitted": c["emitted"],
            "actual": c["actual"],
            "slot": c["slot"],
            "unique": c["unique"],
            "saved_slot_minus_actual": c["slot"] - c["actual"],
            "headroom_actual_minus_unique": c["actual"] - c["unique"],
            "saved_per_emitted": (c["slot"] - c["actual"]) / c["emitted"],
            "headroom_per_emitted": (c["actual"] - c["unique"]) / c["emitted"],
        }
        for p, c in sorted(per_path.items())
    }
    out["marginal_bytes_per_row"] = {
        p: {str(j): {"actual": m[0][j] / m[1][j], "unique": m[0][("unique", j)] / m[1][j], "n": m[1][j]}
            for j in sorted(m[1])}
        for p, m in sorted(marginal.items())
    }
    out["by_call_streams"] = {
        str(k): {"blocks": v["blocks"], "emitted": v["emitted"],
                 "actual_per_emitted": v["actual"] / v["emitted"], "slot_per_emitted": v["slot"] / v["emitted"],
                 "unique_per_emitted": v["unique"] / v["emitted"]}
        for k, v in sorted(by_size.items(), key=lambda kv: (kv[0] is None, kv[0]))
    }
    out["cycle_ms"] = {
        "streams=%d width=%d %s %s" % k: {"n": len(v), "p50": percentile(v, 0.5), "p90": percentile(v, 0.9)}
        for k, v in sorted(cyc.items())
    }
    out["call_ms"] = {
        "%s streams=%d blocks=%d" % k: {"n": len(v), "p50": percentile(v, 0.5), "p90": percentile(v, 0.9)}
        for k, v in sorted(call_ms.items())
    }
    return out


def report(files, expect_layers, counters, mode=None, call_streams=None, exclude_ids=()):
    """Integrity is judged on the whole files; the filter then slices both ranks the same way."""
    ranks = {r: load(path, r) for r, path in sorted(files.items())}
    res = {"schema": VERSION, "bytes": "logical, per rank, not measured DRAM", "observational": True}
    why = []
    for r in (0, 1):
        why += ["rank %d: %s" % (r, w) for w in (integrity(ranks[r]) if r in ranks else ["file missing"])]
    if 0 in ranks and 1 in ranks and ranks[0][0] and ranks[1][0]:
        if {k: ranks[0][0].get(k) for k in ("model", "bytes")} != {k: ranks[1][0].get(k) for k in ("model", "bytes")}:
            why.append("rank headers differ (model or byte sizes)")
    # rank agreement and block completeness on the full captures, so a filter cannot hide corruption
    if len(ranks) == 2:
        full = compare_ranks(ranks[0], ranks[1])
        if full:
            why.append("rank mismatch in the full captures: %d differences, first %r" % (len(full), full[0]))
    for r, loaded in ranks.items():
        problems = analyse(loaded, expect_layers)["problems"]
        if problems:
            why.append("rank %d full capture: incomplete blocks %s" % (r, problems))
    res["integrity"] = why
    sliced, info = {}, {}
    for r, loaded in ranks.items():
        sliced[r], info[r] = select(loaded, mode, call_streams, exclude_ids)
    res["slice"] = info[0]
    if 1 in ranks and info[1]["calls_kept"] != info[0]["calls_kept"]:
        why.append("filter kept %d calls on rank 0 and %d on rank 1" % (info[0]["calls_kept"], info[1]["calls_kept"]))
    res["rank_diffs"] = compare_ranks(sliced[0], sliced[1]) if len(ranks) == 2 else "rank 1 file missing"
    res["rank0"] = analyse(sliced[0], expect_layers)
    res["rank1"] = analyse(sliced[1], expect_layers) if 1 in ranks else None
    res["physical_counters"] = counters or UNAVAILABLE
    res["clean"] = not why and res["rank_diffs"] == [] and res["rank0"]["blocks_seen"] > 0 \
        and all(res[r]["problems"] == {} for r in ("rank0", "rank1"))
    return res


def render(res):
    p = []
    a = res["rank0"]
    p.append("verification MoE traffic (rank 0; logical bytes per rank, observational)")
    d = res["rank_diffs"]
    p.append("rank comparison: " + ("rank 1 missing" if isinstance(d, str) else "identical routes/accepts" if not d else "%d DIFFERENCES, first %r" % (len(d), d[0])))
    p.append("integrity: " + ("clean (headers, summaries, per-call and total block counts agree on both ranks)" if not res["integrity"]
                              else "NOT CLEAN: " + "; ".join(res["integrity"])))
    sl = res["slice"]
    p.append("slice: %d of %d calls kept (%d blocks); filter %s; excluded by request id: %d calls, ids %s; ids in file %s"
             % (sl["calls_kept"], sl["calls_in_file"], sl["blocks_kept"], sl["filter"], sl["calls_excluded_by_id"],
                sl["request_ids_excluded"], sl["request_ids_in_file"]))
    p.append("coverage (rank 0): %d/%d blocks complete, problems %s%s" % (a["blocks_complete"], a["blocks_seen"], a["problems"] or "none",
             "" if res["rank1"] is None else "; rank 1: %d/%d, problems %s" % (res["rank1"]["blocks_complete"],
             res["rank1"]["blocks_seen"], res["rank1"]["problems"] or "none")))
    p.append("emitted %d; width histogram %s; accepted histogram %s" % (a["emitted"], a["width_hist"], a["accepted_hist"]))
    if a["emitted"]:
        b = a["bytes_per_emitted"]
        p.append("Σlogical bytes / Σemitted (pooled): actual %.3e, per-slot %.3e, unique-pass %.3e; shared expert %.3e (separate)"
                 % (b["actual"], b["slot"], b["unique"], b["shared"]))
    for path, v in a["per_path"].items():
        p.append("path %-7s blocks %d actual %.3e slot %.3e unique %.3e | saved(slot-actual)/emitted %.3e headroom(actual-unique)/emitted %.3e"
                 % (path, v["blocks"], v["actual"], v["slot"], v["unique"], v["saved_per_emitted"], v["headroom_per_emitted"]))
    for path, rows in a["marginal_bytes_per_row"].items():
        p.append("marginal bytes per layer, one more row, path %s (mean over the blocks and layers that have that row; row index: actual/unique): %s"
                 % (path, " ".join("%s:%.2e/%.2e(n=%d)" % (j, v["actual"], v["unique"], v["n"]) for j, v in rows.items())))
    for k, v in a["by_call_streams"].items():
        p.append("call size %s streams: blocks %d emitted %d bytes/emitted actual %.3e slot %.3e unique %.3e"
                 % (k, v["blocks"], v["emitted"], v["actual_per_emitted"], v["slot_per_emitted"], v["unique_per_emitted"]))
    for k, v in a["cycle_ms"].items():
        p.append("stream cycle ms %s: n=%d p50 %.2f p90 %.2f (overlaps other streams of the batch)" % (k, v["n"], v["p50"], v["p90"]))
    for k, v in a["call_ms"].items():
        p.append("call ms %s: n=%d p50 %.2f p90 %.2f" % (k, v["n"], v["p50"], v["p90"]))
    c = res["physical_counters"]
    p.append("physical DRAM counters: %s%s" % (c["status"], " (%s)" % c["reason"] if c["status"] == "unavailable" else ""))
    return "\n".join(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--rank0")
    ap.add_argument("--rank1")
    ap.add_argument("--layers", type=int, help="layers per block (default: the header's)")
    ap.add_argument("--mode", choices=("solo", "batch"), help="keep only calls of this mode")
    ap.add_argument("--call-streams", help="keep only calls with this many streams (comma list)")
    ap.add_argument("--exclude-ids", help="drop every call that carries one of these request ids (e.g. the warm-up)")
    ap.add_argument("--counters", help="JSON of a validated physical counter measurement")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    r0 = a.rank0 or (a.run_dir and "%s/rank0/verify-moe.jsonl" % a.run_dir)
    r1 = a.rank1 or (a.run_dir and "%s/rank1/verify-moe.jsonl" % a.run_dir)
    if not r0 or not r1:
        ap.error("give a run directory or --rank0 and --rank1")
    counters = json.load(open(a.counters)) if a.counters else None
    try:
        ints = lambda v: {int(x) for x in v.split(",")} if v else None
        res = report({0: r0, 1: r1}, a.layers, counters, a.mode, ints(a.call_streams), ints(a.exclude_ids) or ())
    except (ValueError, OSError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    print(json.dumps(res, indent=1) if a.json else render(res))
    return 0 if res["clean"] else 1


# ---- fixtures ----

HEADER = {"v": 1, "kind": "header", "size": 2, "run": None,
          "model": {"layers": 2, "n_experts": 384, "topk": 2, "dim": 5120, "inter_local": 1152, "grouped_rows": 3, "grouped_rows_rows": 3,
                    "mma_max_rows": 16, "caps": {"up": 2, "down": 4}, "shared_rows_per_pass": 16,
                    "shared_rows_per_pass_rows": 2},
          "bytes": dict(DEFAULT_BYTES, shared_up=12_165_120, shared_down=6_082_560, router=3_932_160)}


def _layer(path, counts, n, l, prefix=None):
    s, u, up, down = passes(path, list(counts.values()))
    sh = {"grouped": -(-n // 16), "grouped-rows": -(-n // 2)}.get(path, 1)
    ly = {"l": l, "path": path, "counts": {str(k): v for k, v in counts.items()}, "slots": s, "unique": u, "up": up,
          "down": down, "shared_up": sh, "shared_down": sh}
    if prefix:
        ly["prefix"] = prefix
    return ly


def _block(rank, call, blk, path, streams, counts, prefix=None, ms=5.0):
    """streams: (id, width, accepted); counts: expert histogram used for every layer."""
    n = sum(w for _, w, _ in streams)
    st = [{"slot": i, "id": sid, "cycle": 0, "width": w, "uncapped": w, "context": 100, "sampled": True,
           "outcome": {"accepted": a, "in_graph": a, "emitted": a + 1, "exact": True, "copy": False, "prepared": True,
                       "adopted": True, "ms": ms}, "error": None} for i, (sid, w, a) in enumerate(streams)]
    return {"v": 1, "kind": "block", "rank": rank, "call": call, "block": blk, "n": n, "path": path, "mma": True,
            "streams": st, "digest": "d%d_%d" % (call, blk), "layers": [_layer(path, counts, n, l, prefix) for l in range(2)]}


def _write(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))


def self_test():
    import tempfile

    assert passes("grouped", [1, 2, 3, 4, 5]) == (15, 5, 9, 6)  # caps: slots 15, unique 5, up 9, down 6
    assert passes("grouped-rows", [1, 2, 3, 4, 5]) == (15, 5, 9, 6)
    assert passes("grouped-native", [1, 2, 3, 4, 5]) == (15, 5, 9, 6)
    assert passes("rows", [1, 2, 3, 4, 5]) == (15, 5, 15, 15)
    assert passes("tiles", [3, 3]) == (6, 2, 6, 6)
    assert DEFAULT_BYTES["up_item"] + DEFAULT_BYTES["down_item"] == DEFAULT_BYTES["expert"]
    E = DEFAULT_BYTES["expert"]

    def rank(r, drop_summary=False, extra=None):
        # call 7: grouped block, streams widths 2+3 (n 5, top_k 2 -> S 10); call 8: rows block, width 2 (S 4).
        pre = {"unique": [2, 3, 4, 4, 4], "up": [2, 3, 4, 5, 6], "down": [2, 3, 4, 4, 4]}
        recs = [dict(HEADER, rank=r),
                {"v": 1, "kind": "call", "rank": r, "call": 7, "mode": "batch", "streams": 2, "verified": 2, "blocks": 1,
                 "ok": True, "times_ms": {"scope": "call", "total": 41.0}},
                {"v": 1, "kind": "call", "rank": r, "call": 8, "mode": "solo", "streams": 1, "verified": 1, "blocks": 1,
                 "ok": True, "times_ms": {"scope": "call", "total": 20.0}},
                _block(r, 7, 0, "grouped", [(10, 2, 1), (11, 3, 2)], {0: 4, 1: 3, 2: 2, 3: 1}, pre),
                _block(r, 8, 0, "rows", [(10, 2, 1)], {5: 2, 6: 2}, ms=3.0)]
        if extra:
            extra(recs)
        if not drop_summary:
            recs.append({"v": 1, "kind": "summary", "rank": r, "calls": 2, "blocks": 2, "written": 2, "dropped_calls": 0,
                         "dropped_blocks": 0, "skipped_calls": 0, "write_errors": 0, "unread": 0, "failed_blocks": 0, "truncated": False,
                         "budget_calls": 0, "budget_blocks": 0, "after_stop_calls": 0, "interrupted": False, "clean": True})
        return recs

    def run(mut0=None, mut1=None, filt=None, **kw):
        with tempfile.TemporaryDirectory() as d:
            f = {}
            for r, mut in ((0, mut0), (1, mut1)):
                recs = rank(r, **(kw if r == 0 else {}))
                if mut:
                    mut(recs)
                f[r] = Path(d) / ("rank%d" % r) / "verify-moe.jsonl"
                _write(f[r], recs)
            return report(f, None, None, **(filt or {}))

    res = run()
    a = res["rank0"]
    assert res["rank_diffs"] == [], res["rank_diffs"]
    assert a["blocks_complete"] == 2 and a["coverage"] == 1.0 and not a["problems"]
    assert res["integrity"] == [] and res["clean"] and res["slice"]["calls_kept"] == 2
    assert a["emitted"] == (2 + 3) + 2
    assert a["width_hist"] == {2: 2, 3: 1} and a["accepted_hist"] == {1: 2, 2: 1}
    g = a["per_path"]["grouped"]  # counts 4,3,2,1: up 2+2+1+1=6, down 1+1+1+1=4, per layer, 2 layers
    assert g["actual"] == 2 * (6 * DEFAULT_BYTES["up_item"] + 4 * DEFAULT_BYTES["down_item"])
    assert g["slot"] == 2 * 10 * E and g["unique"] == 2 * 4 * E
    assert g["saved_per_emitted"] == (g["slot"] - g["actual"]) / 5
    r = a["per_path"]["rows"]
    assert r["actual"] == r["slot"] == 2 * 4 * E and r["headroom_actual_minus_unique"] == 2 * 2 * E
    assert a["bytes_per_emitted"]["actual"] == (g["actual"] + r["actual"]) / 7  # pooled, not a mean of ratios
    assert a["bytes_total"]["shared"] == 2 * 1 * (12_165_120 + 6_082_560) + 2 * 1 * (12_165_120 + 6_082_560)
    mg = a["marginal_bytes_per_row"]["grouped"]
    assert mg["0"]["actual"] == 2 * DEFAULT_BYTES["up_item"] + 2 * DEFAULT_BYTES["down_item"]
    assert mg["3"]["actual"] == DEFAULT_BYTES["up_item"] and mg["3"]["unique"] == 0
    assert a["cycle_ms"]["streams=2 width=3 grouped ragged"]["p50"] == 5.0
    assert a["call_ms"]["solo streams=1 blocks=1"]["p90"] == 20.0
    assert res["physical_counters"]["status"] == "unavailable" and res["physical_counters"]["bytes_read"] is None
    assert "unavailable" in render(res) and "identical" in render(res)

    def flip_route(recs):
        c = recs[3]["layers"][0]["counts"]
        c["9"] = c.pop("0")
    assert run(mut1=flip_route)["rank_diffs"][0][0] == "layer routes differ"

    def flip_digest(recs):
        recs[3]["digest"] = "x"
    assert run(mut1=flip_digest)["rank_diffs"][0][0] == "block path/rows/digest differ"

    def flip_accept(recs):
        s = recs[3]["streams"][0]["outcome"]
        s["accepted"], s["emitted"] = 0, 1
    assert run(mut1=flip_accept)["rank_diffs"][0][0] == "stream widths/accepts differ"

    def lose_block(recs):
        recs.pop(4)
    res = run(mut1=lose_block)
    assert res["rank_diffs"] == [("block on one rank only", (8, 0))] and res["rank1"]["blocks_seen"] == 1

    def lose_layer(recs):
        recs[3]["layers"].pop()
    assert run(mut0=lose_layer)["rank0"]["problems"] == {"block with missing layers": 1}

    def lose_outcome(recs):
        recs[4]["streams"][0]["outcome"] = None
        recs[4]["streams"][0]["error"] = "failed"
    res = run(mut0=lose_outcome)["rank0"]
    assert res["problems"] == {"block without outcome": 1} and res["blocks_complete"] == 1 and res["emitted"] == 5

    def bad_width(recs):
        recs[3]["streams"][0]["width"] = 3
    assert run(mut0=bad_width)["rank0"]["problems"] == {"width/rows mismatch": 1}

    def multi(recs):  # two blocks in one call, ordered by block index
        recs.insert(5, _block(0, 8, 1, "rows", [(12, 2, 0)], {1: 2, 2: 2}))
    res = run(mut0=multi)
    assert res["rank0"]["blocks_complete"] == 3 and res["rank0"]["emitted"] == 8

    res = run(drop_summary=True)
    assert not res["clean"] and any("summary missing" in w for w in res["integrity"]) and "NOT CLEAN" in render(res)

    # marginal rows average only over the blocks/layers that have the row: a short grouped block must not dilute row 3
    def short(recs):
        short_pre = {"unique": [2, 3], "up": [2, 3], "down": [2, 3]}
        recs.insert(5, _block(0, 7, 1, "grouped", [(12, 2, 0)], {1: 2, 2: 2}, short_pre))
        recs[1]["blocks"] = 2
        recs[1]["verified"] = 3
        recs[-1]["blocks"] = 3
    m = run(mut0=short)["rank0"]["marginal_bytes_per_row"]["grouped"]
    assert m["3"]["actual"] == DEFAULT_BYTES["up_item"] and m["3"]["n"] == 2 and m["0"]["n"] == 4
    assert m["3"]["actual"] == mg["3"]["actual"]

    # integrity: deleting a block from both ranks while calls and summaries stay intact is not clean
    def drop_first_block(recs):
        recs.pop(3)
    res = run(drop_first_block, drop_first_block)
    assert res["rank_diffs"] == [] and not res["clean"]
    assert any("advertises 1 blocks" in w or "advertises 2 blocks" in w for w in res["integrity"]), res["integrity"]
    res_cli = render(res)
    assert "NOT CLEAN" in res_cli

    def empty(recs):
        del recs[:]
    res = run(empty, empty)
    assert not res["clean"] and res["rank_diffs"] == [] and any("header missing" in w for w in res["integrity"])

    def only_rank1_dropped(recs):
        recs[-1]["dropped_blocks"] = 3
        recs[-1]["truncated"] = True
    res = run(mut1=only_rank1_dropped)
    assert not res["clean"] and all(w.startswith("rank 1") for w in res["integrity"]) and "rank 1:" in render(res)

    def interrupted(recs):
        recs[-1]["interrupted"] = True
    assert any("interrupted" in w for w in run(mut0=interrupted)["integrity"])

    def writer_unclean(recs):
        recs[-1]["clean"] = False
    assert any("clean=false" in w for w in run(mut1=writer_unclean)["integrity"])
    for key in ("budget_calls", "budget_blocks", "after_stop_calls"):
        def budget(recs, key=key):
            recs[-1][key] = 2
        assert not run(mut0=budget)["clean"]

    def no_flag(recs):
        del recs[-1]["clean"]
    assert run(mut0=no_flag)["clean"]  # older v1 trace: judged by the other checks

    def header_differs(recs):
        recs[0]["bytes"] = dict(recs[0]["bytes"], up_item=1)
    assert any("headers differ" in w for w in run(mut1=header_differs)["integrity"])

    def call_block_count(recs):
        recs[1]["blocks"] = 2
    assert not run(call_block_count, call_block_count)["clean"]

    # corruption in a block the filter removes still fails the run
    def lose_layer1(recs):
        recs[4]["layers"].pop()  # rank 1's call-8 block (width 2, request id 10 only)
    bad = run(mut1=lose_layer1, filt={"exclude_ids": {10}})
    assert bad["slice"]["calls_kept"] == 0 and not bad["clean"]
    assert any("rank mismatch in the full captures" in w or "full capture" in w for w in bad["integrity"])
    bad = run(mut1=lose_layer1, filt={"call_streams": {2}})
    assert not bad["clean"] and any("rank 1 full capture" in w for w in bad["integrity"])

    # a partial final line (failed write, no summary) is tolerated and not clean
    with tempfile.TemporaryDirectory() as d:
        f = {}
        for r in (0, 1):
            recs = rank(r)
            f[r] = Path(d) / ("rank%d" % r) / "verify-moe.jsonl"
            _write(f[r], recs[:-1])
            if r == 1:
                with f[r].open("a") as fh:
                    fh.write(json.dumps(recs[-2])[:60])  # cut mid-line, no newline
        res = report(f, None, None)
    assert not res["clean"] and any("partial" in w for w in res["integrity"]), res["integrity"]
    assert res["rank1"]["blocks_seen"] == 2  # the complete lines still count

    # filters are explicit and give accurate slice counts: exclude the warm-up id, a call mode, a call size
    res = run(filt={"exclude_ids": {11}})
    assert res["clean"] and res["slice"]["calls_kept"] == 1 and res["slice"]["calls_excluded_by_id"] == 1
    assert res["slice"]["request_ids_excluded"] == [11] and res["rank0"]["emitted"] == 2
    assert run(filt={"mode": "batch"})["rank0"]["emitted"] == 5
    sz = run(filt={"call_streams": {1}})
    assert sz["slice"]["calls_kept"] == 1 and list(sz["rank0"]["by_call_streams"]) == ["1"] and sz["clean"]
    both = run()["rank0"]["by_call_streams"]
    assert set(both) == {"1", "2"} and both["2"]["emitted"] == 5
    assert not run(filt={"call_streams": {9}})["clean"]  # an empty slice is not a clean result

    def bad_pass(recs):
        recs[3]["layers"][0]["up"] = 99
    try:
        run(mut0=bad_pass)
        raise AssertionError("recorded pass mismatch accepted")
    except ValueError as e:
        assert "recomputed" in str(e)

    for bad in ({"kind": "block", "v": 1, "rank": 0, "call": 0, "block": 0, "n": 1, "path": "x", "layers": []},
                {"kind": "block", "v": 1, "rank": 0, "call": 0, "block": 0, "n": 1, "path": "rows",
                 "layers": [{"l": 0, "counts": {"1": 0}}]},
                {"kind": "block", "v": 2, "rank": 0}, {"kind": "mystery", "v": 1, "rank": 0}):
        with tempfile.TemporaryDirectory() as d:
            _write(Path(d) / "f.jsonl", [bad])
            try:
                load(Path(d) / "f.jsonl", 0)
                raise AssertionError("bad record accepted")
            except ValueError:
                pass
    print("verify-moe report self-test passed (caps, pooled division, rank comparison, coverage, truncation,"
          " multi-block calls, marginal rows, schema rejection, counters unavailable)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
