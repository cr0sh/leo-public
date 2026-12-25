#!/usr/bin/env python3
"""The one-stream served decode baseline (docs/ops.md, "Decode operator profile"): fixed prompts and seeds, a serial
SSE client, and the cycle mix by (depth of the verified draft, verify rows, rows the cycle drafted for the next one).

  tools/decode-profile.py workload --out F.jsonl        # the 12 cases; the long excerpts come from git at REV
  tools/decode-profile.py run --workload F.jsonl --out CLIENT.jsonl [--url U] [--cap N] [--ids A,B]
  tools/decode-profile.py report --launch RUN_DIR:CLIENT.jsonl [--launch ...] [--json]
  tools/decode-profile.py --self-test

`run` sends one request at a time (thinking, reasoning_effort high, which fixes T 1.0; top_p 0.95; the case's seed) after
two uncounted warm-ups. `report` joins the client's records to each rank's `dspark_request` lines in order and refuses a
launch whose ranks disagree on any (depth, R, accepted), whose requests were not alone, or that hit the prefix cache.
The first cycle of a request (its activation) is left out of every cycle statistic, and counted.
"""

import argparse
import hashlib
import http.client
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path

REV = "e741302ba16d1466feeaa96495bc00cbad279c9a"  # the tree the long excerpts are read from
WORKLOAD_SHA256 = "bb6902dd9098dbbeaf8536507980b94a45c953a879eb2bd3bc299e5cf65c0a4c"  # what `workload` must write
CUTS = {"4.6k": 15850, "16.6k": 57500}  # characters of the excerpt
CODE = [
    "Implement an offline algorithm in Python to answer queries asking for the kth smallest integer in an array "
    "subrange, with point updates interspersed. Work through the invariants, coordinate compression for updates, edge "
    "cases and complexity before giving runnable code and tests.",
    "Design and implement an iterator in Rust that merges k sorted, overlapping half-open interval streams lazily with "
    "O(k) memory. Reason carefully about empty streams, adjacent intervals, unbounded input and overflow; give code "
    "and tests.",
    "In Python, implement a solver for the minimum cost circulation problem with both lower and upper edge bounds, "
    "returning the flow for each input edge or an infeasibility certificate. Explain the proof, negative cycles, "
    "parallel edges, and complexity; include tests.",
    "Implement a TypeScript function for incremental topological order maintenance under edge insertions. Reject each "
    "cycle-creating insert without modifying state, return a cycle witness, and preserve stable order for untouched "
    "vertices. Work through several corner cases, then give code and tests.",
]
PROSE = [
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Explain to a curious teenager why the sky is blue and sunsets are red.",
    "Write a persuasive letter to a city council asking for more public libraries.",
    "Describe a walk through a busy morning market in a coastal town.",
]
QUESTIONS = [
    "Using only the excerpt, trace the scheduling paths that can delay a decoding stream; distinguish policy, CPU and "
    "device waits. Work through edge cases and propose falsifiable tests.",
    "Using only the excerpt, explain how the engine reasons about active sequences, prefill and decode work, "
    "cancellation and cross-rank consistency. Compare alternatives and propose a controlled ablation.",
]


def workload():
    git = lambda *a: subprocess.run(["git", *a], check=True, capture_output=True, text=True).stdout
    paths = ["docs/design.md"] + sorted(
        p for p in git("ls-tree", "--name-only", REV, "crates/leo-engine/src/").split() if p.endswith(".rs")
    )
    corpus = "\n\n".join(f"## {p}\n{git('show', f'{REV}:{p}')}" for p in paths)
    cases = [("short", f"short-{i}", 25100 + i, q) for i, q in enumerate(CODE + PROSE)]
    for s, name in enumerate(CUTS):
        for i, q in enumerate(QUESTIONS):
            n = 2 * s + i
            cases.append((name, f"long-{n}", 25200 + n, f"Excerpt:\n{corpus[: CUTS[name]]}\n\nQuestion: {q}"))
    return [dict(id=i, set=s, seed=seed, content=c) for s, i, seed, c in cases]


def record(url, case, cap, warmup):
    # The first line makes every prompt distinct from its first block, so nothing is served from the prefix cache.
    nonce = "warm" if warmup else "base"
    body = json.dumps(dict(
        model="deepseek-v4.1-flash", reasoning_effort="high", top_p=0.95, seed=case["seed"], max_tokens=cap,
        stream=True, stream_options={"include_usage": True},
        messages=[{"role": "user", "content": f"Document index: {nonce}/{case['id']}.\n\n{case['content']}"}],
    )).encode()
    u = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
    stamps, pieces, usage, finish, rid, done = [], [], None, None, None, False
    t0 = time.perf_counter_ns()
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise SystemExit(f"{case['id']}: HTTP {res.status}: {res.read()[:300]!r}")
        for line in iter(res.readline, b""):
            ts = time.perf_counter_ns()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            v = json.loads(data)
            if "error" in v:
                raise SystemExit(f"{case['id']}: {v['error']}")
            rid, usage = v["id"], v.get("usage") or usage
            for c in v.get("choices", []):
                finish = c.get("finish_reason") or finish
                part = {k: c["delta"][k] for k in ("content", "reasoning_content") if c.get("delta", {}).get(k)}
                if part:
                    stamps.append((ts - t0) / 1e6)
                    pieces.append(part)
    finally:
        conn.close()
    if not (done and finish and usage and len(stamps) > 1):
        raise SystemExit(f"{case['id']}: incomplete response")
    return dict(id=case["id"], set=case["set"], seed=case["seed"], cap=cap, warmup=warmup,
                response_id=rid, finish=finish, usage=usage, stamps_ms=stamps,
                sha256=hashlib.sha256(json.dumps(pieces, sort_keys=True).encode()).hexdigest())


def run(a):
    cases = {c["id"]: c for c in map(json.loads, Path(a.workload).read_text().splitlines())}
    ids = a.ids.split(",") if a.ids else list(cases)
    warm = [w for w in ("short-0", "long-0") if w in cases]
    with open(a.out, "w") as f:
        for i, w in [(i, True) for i in warm] + [(i, False) for i in ids]:
            r = record(a.url, cases[i], 256 if w else a.cap, w)
            f.write(json.dumps(r) + "\n")
            f.flush()
            time.sleep(0.05)


def requests(log):
    """The rank log's `dspark_request` records and the `sequence ended` digests, by request id, in log order."""
    recs, ends = [], {}
    for line in Path(log).read_text(errors="replace").splitlines():
        if line.startswith('{"event":"dspark_request"'):
            recs.append(json.loads(line))
        elif m := re.search(r"sequence ended id=(\d+) tokens=(\d+) digest=(\w+).*batched_cycles=(\d+)", line):
            ends[int(m[1])] = dict(tokens=int(m[2]), digest=m[3], batched=int(m[4]))
    return recs, ends


def quant(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    i = int(k)
    return xs[i] + (xs[min(i + 1, len(xs) - 1)] - xs[i]) * (k - i)


def join(run_dir, client):
    """One launch's measured requests: client record, rank 0's and rank 1's cycles. Raises on any mismatch."""
    recs = [json.loads(x) for x in Path(client).read_text().splitlines()]
    (r0, e0), (r1, e1) = (requests(Path(run_dir) / f"rank{r}" / "log") for r in (0, 1))
    if not len(recs) == len(r0) == len(r1):
        raise ValueError(f"{run_dir}: {len(recs)} client records, {len(r0)} / {len(r1)} rank records")
    out = []
    for c, a, b in zip(recs, r0, r1):
        sig = [x[:3] for x in a["trace"]]
        if a["id"] != b["id"] or sig != [x[:3] for x in b["trace"]] or e0[a["id"]] != e1[b["id"]]:
            raise ValueError(f"{run_dir}: {c['id']}: the ranks differ")
        if e0[a["id"]]["batched"] or any(len(x) > 5 and x[5] != 1 for x in a["trace"]):
            raise ValueError(f"{run_dir}: {c['id']}: not alone")
        # The client's usage leaves out the EOS token the rank counts.
        if not 0 <= e0[a["id"]]["tokens"] - c["usage"]["completion_tokens"] <= 1:
            raise ValueError(f"{run_dir}: {c['id']}: {c['usage']} against {e0[a['id']]}")
        if (c["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"):
            raise ValueError(f"{run_dir}: {c['id']}: served from the prefix cache")
        if not c["warmup"]:
            out.append(dict(c, launch=str(run_dir), digest=e0[a["id"]]["digest"], c0=a["trace"], c1=b["trace"]))
    return out


def summarize(reqs):
    """One cell's statistics over its requests."""
    span = sum(r["stamps_ms"][-1] - r["stamps_ms"][0] for r in reqs)
    toks = sum(r["usage"]["completion_tokens"] - 1 for r in reqs)
    gaps = [b - a for r in reqs for a, b in zip(r["stamps_ms"], r["stamps_ms"][1:])]
    cycles = [(x, y) for r in reqs for x, y in zip(r["c0"][1:], r["c1"][1:])]
    total = sum(x[3] for x, _ in cycles)
    classes = defaultdict(list)
    for x, y in cycles:
        classes[(x[0], x[1], x[7])].append((x[3], y[3], x[2]))
    return dict(
        requests=len(reqs), tokens=toks, tok_s=1e3 * toks / span,
        prompt_tokens=sorted({r["usage"]["prompt_tokens"] for r in reqs}),
        ttft_p50=quant([r["stamps_ms"][0] for r in reqs], 0.5),
        gap={f"p{round(100 * q)}": quant(gaps, q) for q in (0.5, 0.95, 0.99)} | {"max": max(gaps)},
        cycles=len(cycles), cycle_mean=total / len(cycles), activation_mean=statistics.mean(r["c0"][0][3] for r in reqs),
        tokens_per_cycle=sum(x[2] + 1 for x, _ in cycles) / len(cycles),
        client_minus_cycles=(span - sum(x[3] for r in reqs for x in r["c0"][1:])) / len(cycles),
        classes=[dict(
            depth=d, rows=r, drafted=k, n=len(v), cycle_share=len(v) / len(cycles), time_share=sum(x[0] for x in v) / total,
            p50=quant([x[0] for x in v], 0.5), p95=quant([x[0] for x in v], 0.95), mean=statistics.mean(x[0] for x in v),
            rank1_p50=quant([x[1] for x in v], 0.5), tokens=statistics.mean(x[2] + 1 for x in v),
        ) for (d, r, k), v in sorted(classes.items())],
    )


def report(a):
    launches = [join(*x.rsplit(":", 1)) for x in a.launch]
    sig = [{r["id"]: (r["digest"], r["sha256"], [x[:3] for x in r["c0"]]) for r in l} for l in launches]
    same = all(s == sig[0] for s in sig)
    reqs = [r for l in launches for r in l]
    sets = list(dict.fromkeys(r["set"] for r in reqs))
    cells = {"all": reqs} | {s: [r for r in reqs if r["set"] == s] for s in sets}
    cells |= {f"launch {i}: {s}": [r for r in l if r["set"] == s] for i, l in enumerate(launches) for s in sets}
    out = {k: summarize(v) for k, v in cells.items() if v}
    if a.json:
        print(json.dumps(dict(launches_identical=same, cells=out)))
        return
    print(f"launches: {len(launches)}; tokens and cycles identical across launches: {same}\n")
    print("| Cell | requests / tokens | tok/s | gap p50 / p95 / p99 / max ms | TTFT p50 | cycle mean ms | tokens per cycle |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for k, s in out.items():
        g = s["gap"]
        print(f"| {k} | {s['requests']} / {s['tokens']} | {s['tok_s']:.2f} | {g['p50']:.2f} / {g['p95']:.2f} / "
              f"{g['p99']:.2f} / {g['max']:.1f} | {s['ttft_p50']:.0f} | {s['cycle_mean']:.2f} | {s['tokens_per_cycle']:.3f} |")
    print("\n| Cell | depth | R | drafted | cycles (share) | time share | rank 0 p50 / p95 / mean ms | rank 1 p50 | tokens |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in ["all", *sets]:
        for c in out[k]["classes"]:
            print(f"| {k} | {c['depth']} | {c['rows']} | {c['drafted']} | {c['n']} ({c['cycle_share']:.1%}) | {c['time_share']:.1%} | "
                  f"{c['p50']:.2f} / {c['p95']:.2f} / {c['mean']:.2f} | {c['rank1_p50']:.2f} | {c['tokens']:.3f} |")


def self_test():
    import tempfile

    assert quant([1, 2, 3, 4], 0.5) == 2.5
    with tempfile.TemporaryDirectory() as d:
        trace = [[5, 2, 1, 25.0, 2, 1, 0, 5], [5, 2, 1, 20.0, 2, 1, 0, 5], [1, 2, 0, 18.0, 2, 1, 0, 1]]

        def rank(r, trace, batched=0):
            p = Path(d) / f"rank{r}"
            p.mkdir(exist_ok=True)
            rec = json.dumps(dict(event="dspark_request", rank=r, id=1, trace=trace), separators=(",", ":"))
            end = f'INFO sequence ended id=1 tokens=6 digest=ab mode="dspark" batched_cycles={batched} max_spec_b=0'
            (p / "log").write_text(f"{rec}\n{end}\n")

        rank(0, trace)
        rank(1, trace)
        c = dict(id="a", set="s", seed=1, warmup=False, sha256="x", stamps_ms=[100, 120, 120, 138, 138.5],
                 usage=dict(completion_tokens=6, prompt_tokens=9))
        client = Path(d) / "c.jsonl"
        client.write_text(json.dumps(c) + "\n")
        s = summarize(join(d, client))
        assert s["cycles"] == 2 and s["tokens_per_cycle"] == 1.5 and s["activation_mean"] == 25.0
        assert abs(s["classes"][0]["time_share"] - 18 / 38) < 1e-12 and abs(s["client_minus_cycles"] - 0.25) < 1e-12
        for bad in ([trace[0], [5, 2, 0, 20.0, 2, 1, 0, 5], trace[2]], trace[:2]):
            rank(1, bad)
            try:
                join(d, client)
                raise AssertionError("a rank mismatch passed")
            except ValueError as e:
                assert "differ" in str(e)
        rank(0, trace, 1)
        rank(1, trace, 1)
        try:
            join(d, client)
            raise AssertionError("a batched request passed")
        except ValueError as e:
            assert "alone" in str(e)
    print("self-test ok")


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("workload")
    p.add_argument("--out", required=True)
    p = sub.add_parser("run")
    p.add_argument("--workload", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--url", default="http://localhost:18080")
    p.add_argument("--cap", type=int, default=1024)
    p.add_argument("--ids")
    p = sub.add_parser("report")
    p.add_argument("--launch", action="append", required=True, metavar="RUN_DIR:CLIENT.jsonl")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.cmd == "workload":
        data = "".join(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n" for c in workload())
        if (got := hashlib.sha256(data.encode()).hexdigest()) != WORKLOAD_SHA256:
            raise SystemExit(f"the workload differs from the profiled one: SHA-256 {got}, expected {WORKLOAD_SHA256}")
        Path(a.out).write_text(data)
    else:
        {"run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
