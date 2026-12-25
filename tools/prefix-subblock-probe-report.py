#!/usr/bin/env python3
"""The exactness report of the sub-block prefix-reuse sweep (`probe prefill --parts replay`, both ranks' records).

  tools/prefix-subblock-probe-report.py offgrid COHORT RANK0.jsonl RANK1.jsonl
  tools/prefix-subblock-probe-report.py grid BASE_RANK0.jsonl BASE_RANK1.jsonl NEW_RANK0.jsonl NEW_RANK1.jsonl
  tools/prefix-subblock-probe-report.py deep MANIFEST --rank0 RECORDS.jsonl... --rank1 RECORDS.jsonl...
  tools/prefix-subblock-probe-report.py deep-compare MANIFEST --base RECORDS.jsonl... --new RECORDS.jsonl...

`offgrid` (the new build, tools/prefix-subblock-cohort.py's cohort-offgrid.jsonl):
  G2 mechanism: every case whose cold chunks the replay reproduces (P on the block grid, or an empty suffix) with a full-span
     lookback (`full_span_exact`) matched cold bit for bit (cache, taps, first-step logits, tokens, scores, DSpark; the probe
     fails the case otherwise, so this lists them and checks the field);
  rank identity: both ranks' records agree on the critical fields; every record says ranks and DSpark identical;
  G3 off-grid chunking is rounding only: lookback >= P (full span), P off the grid, a non-empty suffix: first-step logits
     rel L2 and the paired symmetric dNLL (hit minus cold, nats per token) with its 95% prompt-cluster bootstrap interval,
     gate |dNLL| <= 0.005;
  G4 policy: the same for the lookback 128, next to the on-grid P = 4096 cases of the cohort (informational: the 2026-12-07
     decision waived the +-0.005 band at 128 for on-grid hits).
`grid` (G1, on-grid unchanged): the records of the base and the new build on the on-grid cohort are equal in every score field.
`deep` (deep-manifest.json of the cohort tool's --deep, its shards beside it; one records file per shard and rank, in any
  order): every case of every shard is there once, both ranks' records agree, and each record's cuts are those of the
  plan it names. A short-span case counts as full span only if a case at its depth proved the short span equal to the
  replay of the whole prefix; the report lists which ran what. Then
  gate: the full span's paired symmetric dNLL, |dNLL| <= 0.005 (the point; the interval is shown), over the cases serving
     cuts from the hit (`hit_rule`), all run on one plan: on the grid for a baseline, else from the hit. A case it keeps
     on the grid never counts, whatever plan it ran on;
  information: how the gate's cases spread over depth, kind of text and suffix length, the same for the lookback 128, splits
     by each, and the cases kept on the grid.
`deep-compare` (one rank's records of two builds or plans on that cohort, each already checked with `deep`): the cold
  caches, taps, tokens and logprob bits are equal, and so is the hit's side of a case with equal cuts; then the paired
  difference of dNLL (new minus base) over the cases serving cuts from the hit, pooled and per prompt.
Exit 1 when a gate fails.
"""
import argparse
import hashlib
import json
import math
import os
import random
import statistics
import struct
import sys

CRITICAL = ("id", "P", "suffix_len", "replay_window", "from_cold", "from_hit", "first_step_rel_l2", "dspark_tokens")
DEEP_CRITICAL = CRITICAL + ("plan", "lookback", "cuts", "short_span", "short_span_proven", "full_span_exact", "cold_sha256",
                            "hit_sha256", "max_tokens")
BLOCK = 4096
WINDOW = 128  # the replay before a hit, and the grid a hit ends on
HIT_ORIGIN_MIN = 65536
TOKENS_PER_ROW = 512  # of the context, per row of the last chunk: the tensor-unit attention's limit (takes_nax)
BAND = 0.005


def load(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def replays(path):
    return [r for r in load(path) if r.get("kind") == "replay"]


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def score(row, direction):
    r = row[direction]
    a, b = [list(map(f32, r[k])) for k in ("cold_lp_bits", "hit_lp_bits")]
    assert len(a) == len(b) == len(r["tokens"]) >= 1 and all(map(math.isfinite, a + b))
    return sum(x - y for x, y in zip(a, b)), len(a)


def pooled(groups):
    a, na, b, nb = map(sum, zip(*groups))
    return (a / na + b / nb) / 2, a / na, b / nb


def by_prompt(rows):
    """The scores of `rows` summed per prompt, in the order the prompts appear."""
    clusters = {}
    for r in rows:
        clusters.setdefault(r["id"], []).append(score(r, "from_cold") + score(r, "from_hit"))
    return {k: tuple(map(sum, zip(*x))) for k, x in clusters.items()}


def interval(inputs, stat):
    """The 95% bootstrap interval of `stat` over resampled prompts."""
    prng = random.Random(0x7265706C6179)
    draws = sorted(stat(prng.choices(inputs, k=len(inputs))) for _ in range(10000))

    def pct(p):
        x = p * (len(draws) - 1)
        i = int(x)
        return draws[i] + (draws[min(i + 1, len(draws) - 1)] - draws[i]) * (x - i)
    return pct(0.025), pct(0.975)


def delta(rows):
    """The symmetric dNLL of `rows`, token-weighted per direction, with a 95% prompt-cluster bootstrap interval."""
    inputs = list(by_prompt(rows).values())
    d, a, b = pooled(inputs)
    return d, a, b, *interval(inputs, lambda x: pooled(x)[0]), len(inputs)


HEADER = ["| group | cases | prompts | dNLL (hit-cold) | 95% CI | on cold text | on hit text | max first-step rel L2 | median rel L2 |",
          "|---|---|---|---|---|---|---|---|---|"]


def dnll_row(name, rs):
    """The dNLL of `rs` (None without cases) and its line of the table."""
    if not rs:
        return None, "| %s | 0 | | | | | | | |" % name
    d, a, b, lo, hi, n = delta(rs)
    l2 = [r["first_step_rel_l2"] for r in rs]
    return d, "| %s | %d | %d | %+.5f | [%+.5f, %+.5f] | %+.5f | %+.5f | %.4g | %.4g |" % (
        name, len(rs), n, d, lo, hi, a, b, max(l2), statistics.median(l2))


def key(r):
    return (r["id"], r["P"], r["suffix_len"], r["replay_window"])


def offgrid(cohort, f0, f1):
    fails, out = [], []
    cases = load(cohort)
    want = {(c["id"], p, s, w) for c in cases for p in c["prefixes"] for s in c["suffixes"] for w in c["windows"]}
    ranks = []
    for rank, f in enumerate((f0, f1)):
        rs = sorted(replays(f), key=key)
        if {key(r) for r in rs} != want or len(rs) != len(want):
            fails.append("rank %d: %d records, the cohort has %d cases" % (rank, len(rs), len(want)))
        for r in rs:
            if r.get("rank") != rank or not r["ranks_identical"] or not r["dspark_ranks_identical"]:
                fails.append("rank %d %s: ranks not identical" % (rank, key(r)))
        ranks.append(rs)
    for a, b in zip(*ranks):
        if key(a) != key(b) or any(a[k] != b[k] for k in CRITICAL):
            fails.append("the ranks' records differ at %s" % (key(a),))
    rows = ranks[0]
    out.append("%d cases (%d prompts), both ranks' records compared on %s\n" % (len(rows), len({r["id"] for r in rows}), ", ".join(CRITICAL)))
    exact = [r for r in rows if r["full_span_exact"]]
    wrong = [r for r in exact if r["first_step_rel_l2"] != 0 or r["from_cold"]["cold_lp_bits"] != r["from_cold"]["hit_lp_bits"]]
    out.append("G2 exact full-span cases: %d, with a nonzero difference: %d" % (len(exact), len(wrong)))
    if not exact or wrong:
        fails.append("G2: %d exact cases, %d not exact" % (len(exact), len(wrong)))
    out.append("\n" + HEADER[0])
    out.append(HEADER[1])

    def row(name, rs, gate=False):
        d, line = dnll_row(name, rs)
        out.append(line)
        if gate and rs and abs(d) > BAND:
            fails.append("%s: |dNLL| %.5f > %.3f" % (name, abs(d), BAND))
    off = [r for r in rows if r["P"] % 4096 != 0]
    sfx = [r for r in off if r["suffix_len"] > 0]
    row("G3 off-grid P, full span, suffix > 0 (rounding only)", [r for r in sfx if r["replay_window"] >= r["P"]], gate=True)
    row("G4 off-grid P, lookback 128, suffix > 0", [r for r in sfx if r["replay_window"] == 128])
    row("G4 off-grid P, lookback 128, empty suffix", [r for r in off if r["suffix_len"] == 0 and r["replay_window"] == 128])
    row("on-grid P = 4096, lookback 128 (the cohort's control)", [r for r in rows if r["P"] % 4096 == 0 and r["replay_window"] == 128])
    for p in sorted({r["P"] for r in rows}):
        row("  P = %d, lookback 128" % p, [r for r in rows if r["P"] == p and r["replay_window"] == 128 and r["suffix_len"] > 0])
    tiny = [r for r in rows if 0 < r["suffix_len"] < 32]
    out.append("\nCases with a suffix under 32 rows (the MoE path changes): %d, max rel L2 %.4g" % (
        len(tiny), max((r["first_step_rel_l2"] for r in tiny), default=0)))
    return fails, out


def grid(b0, b1, n0, n1):
    fails, out = [], []
    for name, (x, y) in (("base", (b0, b1)), ("new", (n0, n1))):
        for a, b in zip(sorted(replays(x), key=key), sorted(replays(y), key=key)):
            if any(a[k] != b[k] for k in CRITICAL):
                fails.append("%s: the ranks differ at %s" % (name, key(a)))
    base, new = [sorted(replays(f), key=key) for f in (b0, n0)]
    if [key(r) for r in base] != [key(r) for r in new] or not base:
        fails.append("G1: the builds' case lists differ (%d vs %d)" % (len(base), len(new)))
    diff = [key(a) for a, b in zip(base, new) if any(a[k] != b[k] for k in CRITICAL)]
    out.append("G1 on-grid control: %d cases, %d differ between the base and the new build in %s" % (len(base), len(diff), ", ".join(CRITICAL)))
    for k in diff[:10]:
        out.append("  differs: %s" % (k,))
    if diff:
        fails.append("G1: %d on-grid cases differ" % len(diff))
    return fails, out


def grid_cuts(prefix, suffix, lookback):
    """The rows of each forward when both the replay and the suffix are cut on the absolute block grid."""
    cuts = []
    for lo, hi in ((prefix - lookback, prefix), (prefix, prefix + suffix)):
        while lo < hi:
            end = min(hi, (lo // BLOCK + 1) * BLOCK)
            cuts.append(end - lo)
            lo = end
    return cuts


def hit_cuts(prefix, suffix, lookback):
    """The rows of each forward when the suffix is cut from the hit: the replay up to its last window on the block grid,
    that window with the first block of the suffix, then whole blocks."""
    last = WINDOW + BLOCK
    rest = suffix - BLOCK
    return (grid_cuts(prefix - WINDOW, 0, lookback - WINDOW) + [last] + [BLOCK] * (rest // BLOCK)
            + [rest % BLOCK] * (rest % BLOCK > 0))


PLANS = {"grid": grid_cuts, "hit": hit_cuts}


def hit_rule(prefix, suffix):
    """Whether serving cuts the `suffix` new tokens of a text hit of `prefix` tokens from the hit: leo_model::hit_origin."""
    if prefix < HIT_ORIGIN_MIN or prefix % WINDOW or prefix % BLOCK == 0 or suffix < BLOCK:
        return False
    last = suffix % BLOCK
    if last and last * TOKENS_PER_ROW < prefix + suffix:
        return False
    return math.ceil(suffix / BLOCK) % 2 == 0


def recut(k):
    """Whether serving cuts case `k` from the hit. A replay shorter than the window stays on the grid."""
    _, p, s, w = k
    return min(w, p) >= WINDOW and hit_rule(p, s)


def deep_cohort(manifest_path):
    """The deep cohort's cases by record key, from its manifest and shards, and the manifest."""
    with open(manifest_path) as f:
        manifest = json.load(f)
    cases = {}
    for name, entry in manifest["files"].items():
        with open(os.path.join(os.path.dirname(manifest_path), name), "rb") as f:
            blob = f.read()
        if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
            raise SystemExit("%s is not the manifest's shard" % name)
        for row in map(json.loads, blob.splitlines()):
            for p in row["prefixes"]:
                for s in row["suffixes"]:
                    for w in row["windows"]:
                        cases[row["id"], p, s, w] = {
                            "depth": row["depth"], "kind": row["set"], "proof": s in row["proof_suffixes"],
                            "length": min(manifest["suffix_lengths"], key=lambda n: abs(n - s))}
    return cases, manifest


def deep_records(files, cases, tokens, who, fails):
    """The replay records of `files` by key; a failure unless they are exactly the cohort's cases at its token cap."""
    rs = [r for f in files for r in replays(f)]
    got = {key(r): r for r in rs}
    if len(got) != len(rs) or set(got) != set(cases):
        fails.append("%s: %d records of %d cases, %d missing, %d not in the cohort" % (
            who, len(rs), len(cases), len(set(cases) - set(got)), len(set(got) - set(cases))))
    caps = {r["max_tokens"] for r in rs} - {tokens}
    if caps:
        fails.append("%s: records with %s tokens per direction, the manifest wants %d" % (who, sorted(caps), tokens))
    return {k: got[k] for k in cases if k in got}


def deep(manifest_path, files0, files1):
    fails, out = [], []
    cases, manifest = deep_cohort(manifest_path)
    ranks = []
    for rank, files in enumerate((files0, files1)):
        rs = deep_records(files, cases, manifest["max_tokens"], "rank %d" % rank, fails)
        for k, r in rs.items():
            if r.get("rank") != rank or not r["ranks_identical"] or not r["dspark_ranks_identical"]:
                fails.append("rank %d %s: ranks not identical" % (rank, k))
        ranks.append(rs)
    for k in ranks[0].keys() & ranks[1].keys():
        if any(ranks[0][k][x] != ranks[1][k][x] for x in DEEP_CRITICAL):
            fails.append("the ranks' records differ at %s" % (k,))
    rows = ranks[0]
    if not rows:
        return fails, out
    ran = {}
    for k, r in rows.items():
        ran.setdefault((recut(k), r["plan"]), []).append(k)
    out.append("%d cases (%d prompts), at most %d tokens per direction, both ranks' records compared on %s" % (
        len(rows), len({k[0] for k in rows}), manifest["max_tokens"], ", ".join(DEEP_CRITICAL)))
    for (rule, plan), ks in sorted(ran.items()):
        out.append("  %d cases serving cuts %s, run on the %s plan" % (len(ks), "from the hit" if rule else "on the grid", plan))
    plans = {plan for rule, plan in ran if rule}
    if len(plans) > 1:
        fails.append("the cases cut from the hit ran on several plans: %s" % ", ".join(sorted(plans)))

    proofs = {}
    for k, r in rows.items():
        _, p, s, w = k
        cuts = PLANS.get(r["plan"])
        if r["lookback"] != min(w, p) or not cuts or r["cuts"] != cuts(p, s, r["lookback"]):
            fails.append("%s: lookback %d cut as %s, not the %s plan's" % (k, r["lookback"], r["cuts"], r["plan"]))
        if r["short_span"] != (w < p and w >= 3 * BLOCK and (p - w) % BLOCK == 0):
            fails.append("%s: short_span %s" % (k, r["short_span"]))
        if cases[k]["proof"] and r["short_span"]:
            if r["short_span_proven"]:
                proofs.setdefault(cases[k]["depth"], []).append(k)
            else:
                fails.append("%s: no proof of the short span" % (k,))
    full, near = [], []
    out.append("\n| case | P | suffix | lookback | replayed | serving cuts | plan | cuts |\n|---|---|---|---|---|---|---|---|")
    for k, r in rows.items():
        depth = cases[k]["depth"]
        if r["lookback"] == k[1]:
            what = "the whole prefix"
            full.append(r)
        elif r["short_span"] and depth in proofs:
            what = "the short span, " + ("proven here against the whole prefix" if k in proofs[depth] else
                                         "proven at this depth by %s" % ", ".join(sorted({x[0] for x in proofs[depth]})))
            full.append(r)
        elif r["short_span"]:
            what = "the short span, NOT PROVEN"
            fails.append("%s: a short span without a proof at depth %d" % (k, depth))
        else:
            what = "the window"
            near.append(r)
            if r["lookback"] != 128:
                fails.append("%s: lookback %d is neither 128 nor a full span" % (k, r["lookback"]))
        out.append("| %s | %d | %d | %d | %s | %s | %s | %s |" % (
            k[0], k[1], k[2], r["lookback"], what, "from the hit" if recut(k) else "on the grid", r["plan"], r["cuts"]))

    (gate, full_kept), (near, near_kept) = [
        [[r for r in rs if recut(key(r)) == rule] for rule in (True, False)] for rs in (full, near)]
    lengths = manifest["suffix_lengths"]
    depths, kinds = [sorted({c[x] for c in cases.values()}) for x in ("depth", "kind")]
    out.append("\n| the gate's cases, suffix near | %s |\n|---|%s" % (" | ".join(map(str, lengths)), "---|" * len(lengths)))
    for depth in depths:
        for kind in kinds:
            mine = [cases[key(r)] for r in gate if (cases[key(r)]["depth"], cases[key(r)]["kind"]) == (depth, kind)]
            out.append("| P near %s, %s | %s |" % (depth, kind, " | ".join(str(sum(c["length"] == n for c in mine)) for n in lengths)))

    out += ["", *HEADER]
    d, line = dnll_row("full span (gate)", gate)
    out.append(line)
    if d is None or abs(d) > BAND:
        fails.append("full span: %s" % ("no cases" if d is None else "|dNLL| %.5f > %.3f" % (abs(d), BAND)))
    out.append(dnll_row("lookback 128", near)[1])
    for name, rs in (("full span", gate), ("lookback 128", near)):
        for field, values in (("depth", depths), ("length", lengths), ("kind", kinds)):
            for v in values:
                label = {"depth": "P near %s", "length": "suffix near %s", "kind": "%s"}[field] % v
                out.append(dnll_row("  %s, %s" % (name, label), [r for r in rs if cases[key(r)][field] == v])[1])
    for name, rs in (("full span", full_kept), ("lookback 128", near_kept)):
        out.append(dnll_row("%s, kept on the grid (not in the gate)" % name, rs)[1])
    return fails, out


def deep_compare(manifest_path, base_files, new_files):
    fails, out = [], []
    cases, manifest = deep_cohort(manifest_path)
    base, new = [deep_records(f, cases, manifest["max_tokens"], who, fails)
                 for f, who in ((base_files, "base"), (new_files, "new"))]
    keys = [k for k in cases if k in base and k in new]
    if len({r["rank"] for x in (base, new) for r in x.values()}) != 1:
        fails.append("the records are not all one rank's")
    differ = [k for k in keys if base[k]["cold_sha256"] != new[k]["cold_sha256"]
              or any(base[k]["from_cold"][x] != new[k]["from_cold"][x] for x in ("tokens", "cold_lp_bits"))]
    out.append("cold side: %d cases, %d differ in cache, taps, tokens or logprob bits; plans: base %s, new %s" % (
        len(keys), len(differ), *(sorted({r["plan"] for r in x.values()}) for x in (base, new))))
    fails += ["%s: the cold side differs" % (k,) for k in differ]
    same = [k for k in keys if base[k]["cuts"] == new[k]["cuts"]]
    moved = [k for k in same if any(base[k][x] != new[k][x] for x in ("hit_sha256", "from_cold", "from_hit"))]
    out.append("hit side: %d cases with equal cuts, %d of them differ" % (len(same), len(moved)))
    fails += ["%s: equal cuts, but the hit side differs" % (k,) for k in moved]
    for name, near in (("full span", False), ("lookback 128", True)):
        some = [k for k in keys if (k[3] == 128) == near and recut(k)]
        if not some:
            continue
        a, b = [by_prompt([x[k] for k in some]) for x in (base, new)]
        pairs = [(a[i], b[i]) for i in a]

        def change(x):
            old, now = zip(*x)
            return pooled(now)[0] - pooled(old)[0]
        lo, hi = interval(pairs, change)
        out.append("\n%s: new minus base %+.5f nats per token, 95%% CI [%+.5f, %+.5f]\n" % (name, change(pairs), lo, hi))
        out.append("| prompt | base dNLL | new dNLL | new - base |\n|---|---|---|---|")
        for i in a:
            x, y = pooled([a[i]])[0], pooled([b[i]])[0]
            out.append("| %s | %+.5f | %+.5f | %+.5f |" % (i, x, y, y - x))
    return fails, out


def main(argv):
    if len(argv) == 4 and argv[0] == "offgrid":
        fails, out = offgrid(*argv[1:])
    elif len(argv) == 5 and argv[0] == "grid":
        fails, out = grid(*argv[1:])
    elif argv and argv[0] in ("deep", "deep-compare"):
        ap = argparse.ArgumentParser(prog=argv[0])
        ap.add_argument("manifest")
        sides = ("--rank0", "--rank1") if argv[0] == "deep" else ("--base", "--new")
        for side in sides:
            ap.add_argument(side, nargs="+", required=True, metavar="RECORDS")
        a = vars(ap.parse_args(argv[1:]))
        report = deep if argv[0] == "deep" else deep_compare
        fails, out = report(a["manifest"], *(a[s[2:]] for s in sides))
    else:
        print(__doc__, file=sys.stderr)
        return 2
    print("\n".join(out))
    print("\n%s" % ("FAILED:\n  " + "\n  ".join(fails) if fails else "all gates passed"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
