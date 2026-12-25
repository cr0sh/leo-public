#!/usr/bin/env python3
"""The report of a sub-block prefix-reuse sweep (tools/prefix-subblock-sweep.sh).

  tools/prefix-subblock-report.py SESSION_DIR     prints the report and writes SESSION_DIR/summary.md

Inputs in SESSION_DIR: client.jsonl (tools/prefix-subblock-client.py; the arms are its `phase` values: base, new, cold),
reference.jsonl (the offline analysis, crates/leo-rank/tests/prefix_reuse.rs: per request the true longest common prefix
with every earlier request of its workload, `lcp`, and what design C at 128 tokens would restore, `c128`).

Per workload and arm: hit rate (sum of usage cached_tokens over the sum of context tokens), the tokens lost against the true
LCP, and the median and p90 TTFT per turn index. Then the cost of a restore: for each new-arm request with a cold
reference (same workload, session and turn in the cold arm), the TTFT saved against the restored tokens, sorted by the
restored tokens, with the saved milliseconds per restored token and the smallest restore that saved time (the break-even
MIN_HIT). Last, the interference case (`decode` records): the per-token interval of the beside-stream, alone and
beside each w5 turn. Then, per arm with a prefix log (runs.txt names the launch's run dir), rank 1's prefix.jsonl joined to the requests in
order (by context length): tokens agreed against the cached_tokens the client saw, restore, vote, insert, serialize and
tail milliseconds, tail tokens and bytes, the checkpoint index bytes; and each arm's stats.json. With `ab-*` phases, the paired
A/B of the alternate build (phase ab-A-rN against ab-B-rN: the same request in the same round). All numbers are of the run;
thinking mode, temperature 1.0 forced by the server, top_p 0.95.
"""
import json
import os
import statistics
import sys


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    pass
    return out


def pctile(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def fmt(x, d=0):
    return "-" if x is None else ("%.*f" % (d, x))


def per_token_p50(row):
    """The median per-token interval (ms) after the first event, as the client's t_ms/n give it."""
    t, n = row.get("t_ms") or [], row.get("n") or []
    per = []
    for i in range(1, len(t)):
        per += [(t[i] - t[i - 1]) / n[i]] * n[i]
    return statistics.median(per) if per else None


def read_runs(s):
    runs = {}
    path = os.path.join(s, "runs.txt")
    if os.path.exists(path):
        for ln in open(path):
            if "=" in ln:
                k, v = ln.strip().split("=", 1)
                runs[k] = v
    return runs


def prefix_section(s, rows, out):
    runs = read_runs(s)
    for arm in ("new", "base"):
        recs = sorted(read_jsonl(os.path.join(runs.get(arm, "/nonexistent"), "rank1", "prefix.jsonl")), key=lambda r: r["id"])
        reqs = [r for r in rows if r["phase"] == arm and not r.get("error") and r.get("prompt_tokens")]
        if not recs or not reqs:
            continue
        joined, i = [], 0
        for r in reqs:
            for j in range(i, min(len(recs), i + 4)):
                if recs[j]["ctx"] == r["prompt_tokens"] - 1:
                    joined.append((r, recs[j]))
                    i = j + 1
                    break
        out.append("\n## Prefix log, arm %s (rank 1; %d of %d requests joined)\n" % (arm, len(joined), len(reqs)))
        out.append("| workload | requests | agreed | client cached | partial tokens | restore ms p50/p90 | vote ms p50 | insert ms p50/p90 | serialize ms p50 | tail tokens | tail MiB | tail ms p50 | alias KiB max |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for w in sorted({r["workload"] for r, _ in joined}):
            js = [(r, p) for r, p in joined if r["workload"] == w]
            ps = [p for _, p in js]
            g = lambda k: [p.get(k) or 0 for p in ps]  # the base build's log lacks the sub-block columns
            out.append("| %s | %d | %d | %d | %d | %s/%s | %s | %s/%s | %s | %d | %.1f | %s | %.1f |" % (
                w, len(js), sum(g("agreed")), sum(r.get("cached_tokens") or 0 for r, _ in js), sum(g("partial_tokens")),
                fmt(pctile(g("restore_ms"), 0.5), 1), fmt(pctile(g("restore_ms"), 0.9), 1), fmt(pctile(g("vote_ms"), 0.5), 2),
                fmt(pctile(g("insert_ms"), 0.5), 1), fmt(pctile(g("insert_ms"), 0.9), 1), fmt(pctile(g("serialize_ms"), 0.5), 1),
                sum(g("tail_tokens")), sum(g("tail_bytes")) / 1048576.0, fmt(pctile(g("tail_ms"), 0.5), 1),
                max(g("alias_bytes")) / 1024.0))
        for rank in (0, 1):
            st = os.path.join(s, "stats-%s-rank%d.json" % (arm, rank))
            if os.path.exists(st) and os.path.getsize(st):
                out.append("\nstats.json, arm %s rank %d: `%s`" % (arm, rank, json.dumps(json.load(open(st)), separators=(",", ":"))))


def ab_section(rows, out):
    by = {}
    for r in rows:
        ph = r.get("phase", "")
        if ph.startswith("ab-") and ph != "ab-warm" and not r.get("error") and r.get("workload") != "decode":
            side, rnd = ph.split("-")[1:3]
            by.setdefault((r["workload"], r["session"], r["turn"], rnd), {})[side] = r
    pairs = [v for v in by.values() if "A" in v and "B" in v]
    if not pairs:
        return
    out.append("\n## Paired A/B (ab-A: the new build, ab-B: the alternate), %d pairs of %d requests\n" % (len(pairs), len(by)))
    out.append("| metric | A median | B median | B/A paired median | B/A p10 | B/A p90 |")
    out.append("|---|---|---|---|---|---|")
    for name, key in (("per-stream tok/s", "tok_s"), ("TTFT ms", "ttft_ms"), ("total ms", "total_ms")):
        ps = [(v["A"][key], v["B"][key]) for v in pairs if v["A"].get(key) and v["B"].get(key)]
        if not ps:
            continue
        ratio = [b / a for a, b in ps]
        out.append("| %s | %s | %s | %.4f | %.4f | %.4f |" % (name, fmt(statistics.median(a for a, _ in ps), 1),
                   fmt(statistics.median(b for _, b in ps), 1), statistics.median(ratio), pctile(ratio, 0.1), pctile(ratio, 0.9)))
    same = sum(1 for v in pairs if v["A"].get("completion_tokens") == v["B"].get("completion_tokens"))
    out.append("\nSame completion length in %d of %d pairs (the sampled text is seeded; builds that are bit-identical give equal lengths)." % (same, len(pairs)))


def main(argv):
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    s = argv[0]
    rows = read_jsonl(os.path.join(s, "client.jsonl"))
    ref = {(r["workload"], r["session"], r["turn"]): r for r in read_jsonl(os.path.join(s, "reference.jsonl"))}
    out = []
    p = out.append
    arms = [a for a in ("base", "new", "cold") if any(r["phase"] == a for r in rows)]
    by = {}
    for r in rows:
        if r.get("workload") != "decode":
            by.setdefault((r["phase"], r["workload"], r["session"], r["turn"]), []).append(r)
    workloads = sorted({k[1] for k in by})
    p("# Sub-block prefix reuse: sweep report\n")
    p("Arms: %s. Requests: %d, errors: %d.\n" % (", ".join(arms), len(rows), sum(1 for r in rows if r.get("error"))))
    for w in workloads:
        p("\n## %s\n" % w)
        p("| arm | requests | hit rate | cached tokens | lost vs true LCP | TTFT p50 ms | TTFT p90 ms | decode tok/s p50 |")
        p("|---|---|---|---|---|---|---|---|")
        for a in arms:
            rs = [r for k, v in by.items() if k[0] == a and k[1] == w for r in v if not r.get("error")]
            if not rs:
                continue
            ctx = sum(r["prompt_tokens"] - 1 for r in rs if r.get("prompt_tokens"))
            cached = sum(r.get("cached_tokens") or 0 for r in rs)
            lost = sum(max(0, ref[(w, r["session"], r["turn"])]["lcp"] - (r.get("cached_tokens") or 0))
                       for r in rs if a != "cold" and (w, r["session"], r["turn"]) in ref)
            tt = [r["ttft_ms"] for r in rs if r.get("ttft_ms") is not None]
            ts = [r["tok_s"] for r in rs if r.get("tok_s")]
            p("| %s | %d | %.1f%% | %d | %d | %s | %s | %s |" % (
                a, len(rs), 100.0 * cached / ctx if ctx else 0, cached, lost, fmt(pctile(tt, 0.5)), fmt(pctile(tt, 0.9)),
                fmt(pctile(ts, 0.5), 1)))
        turns = sorted({k[3] for k in by if k[1] == w})
        p("\nTTFT ms by turn index (median over sessions), restored tokens in brackets:\n")
        p("| turn | " + " | ".join(arms) + " |")
        p("|---|" + "---|" * len(arms))
        for t in turns:
            cells = []
            for a in arms:
                rs = [r for k, v in by.items() if k[0] == a and k[1] == w and k[3] == t for r in v if not r.get("error")]
                tt = [r["ttft_ms"] for r in rs if r.get("ttft_ms") is not None]
                c = [r.get("cached_tokens") or 0 for r in rs]
                cells.append("%s [%s]" % (fmt(pctile(tt, 0.5)), fmt(pctile(c, 0.5))) if tt else "-")
            p("| %d | %s |" % (t, " | ".join(cells)))
    # the cost of a restore: new arm against the cold arm, same request
    p("\n## TTFT saved against restored tokens (new arm vs cold arm)\n")
    pairs = []
    for (a, w, sess, t), v in by.items():
        if a != "new":
            continue
        cold = by.get(("cold", w, sess, t))
        if not cold or v[0].get("error") or cold[0].get("error"):
            continue
        n = v[0].get("cached_tokens") or 0
        if v[0].get("ttft_ms") is not None and cold[0].get("ttft_ms") is not None:
            pairs.append((n, cold[0]["ttft_ms"] - v[0]["ttft_ms"], w, sess, t))
    pairs.sort()
    p("| restored tokens | saved ms | workload | session | turn |")
    p("|---|---|---|---|---|")
    for n, saved, w, sess, t in pairs:
        p("| %d | %.0f | %s | %s | %d |" % (n, saved, w, sess, t))
    pos = [(n, sv) for n, sv, *_ in pairs if n > 0]
    if pos:
        per = [sv / n for n, sv in pos]
        p("\nSaved ms per restored token: median %.3f, p10 %.3f, p90 %.3f." % (
            statistics.median(per), pctile(per, 0.1), pctile(per, 0.9)))
        wins = [n for n, sv in pos if sv > 0]
        loses = [n for n, sv in pos if sv <= 0]
        p("Smallest restore that saved time: %s tokens; largest restore that did not: %s tokens (the break-even MIN_HIT lies between; noise is not removed)." % (
            min(wins) if wins else "-", max(loses) if loses else "-"))
    # interference
    dec = [r for r in rows if r.get("workload") == "decode" and not r.get("error") and r["phase"] != "ab-warm"]
    if dec:
        p("\n## Interference: the beside-stream's per-token interval (ms, p50) and tok/s\n")
        p("| phase | tag | per-token p50 ms | tok/s | tokens |")
        p("|---|---|---|---|---|")
        for r in dec:
            p("| %s | %s | %s | %s | %s |" % (r["phase"], r["session"], fmt(per_token_p50(r), 1), fmt(r.get("tok_s"), 1),
                                              r.get("completion_tokens")))
    prefix_section(s, rows, out)
    ab_section(rows, out)
    text = "\n".join(out) + "\n"
    print(text)
    with open(os.path.join(s, "summary.md"), "w") as f:
        f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
