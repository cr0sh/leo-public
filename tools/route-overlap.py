#!/usr/bin/env python3
"""Analyze routed-expert overlap from `leo-rank bench --route-trace` (`routes.jsonl`).

Reports, per layer and averaged across layers:
  1. Distinct experts for B independent sequences (B = 1, 2, 4, 6, 8) at aligned decode
     steps, mixed across sets and within each set (mean, p10, p90), against uniform,
     empirical-marginal, and Zipf baselines.
  2. Distinct experts for R adjacent rows (R = 2..8) of one sequence, from plain decode
     sliding windows and from actual DSpark verify blocks (plus accepted-row slices when
     `accepted` is recorded).
  3. Expert popularity per layer (active experts, perplexity 2^H, Gini, top-10%/20% share).
  4. Routed weight bytes per step per rank at 9.40 MB/expert/rank x n_layers, comparing
     expert-grouped MoE (read each distinct expert once) vs per-row MoE (topk x rows).
  5. Batched DSpark (union mode): distinct experts for the union of B sequences (different
     prompts) that each contribute R adjacent rows: (a) one actual verify block per sequence
     (all rows, and the accepted+1 rows), (b) plain decode windows of R = 2, 3, 4, 6 rows.
     Also the verify blocks' mean rows and mean accepted+1 (tokens per cycle) per set.

A path may carry a tag, `routes.jsonl:TAG`: its records' ids and sets are prefixed with
`TAG/`, so files that reuse prompt ids (e.g. the same prompts in thinking mode) pool without
clashing. Files without a tag are deduplicated by (id, set, config, kind), which merges the
identical rank 0 and rank 1 files.
"""

from __future__ import annotations

import argparse
import array
import base64
import json
import math
import random
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

DEFAULT_N_EXPERTS = 384
DEFAULT_N_LAYERS = 40
DEFAULT_TOPK = 6
DEFAULT_MB_PER_EXPERT = 9.40


@dataclass(frozen=True)
class StepMeta:
    rows: int
    accepted: int | None


@dataclass
class RouteTrace:
    prompt_id: str
    set_name: str
    config: str
    rank: int
    kind: str  # "decode" | "verify"
    n_layers: int
    topk: int
    steps: list[StepMeta]
    # Flat u16 array of shape [total_rows, n_layers, topk]
    ids: array.array

    @property
    def total_rows(self) -> int:
        return sum(s.rows for s in self.steps)

    def row_layer_slice(self, row: int, layer: int) -> array.array:
        stride = self.n_layers * self.topk
        off = row * stride + layer * self.topk
        return self.ids[off : off + self.topk]


def decode_ids_u16(b64: str, expected_elems: int) -> array.array:
    raw = base64.b64decode(b64)
    if len(raw) != expected_elems * 2:
        raise ValueError(
            f"ids_b64 decoded to {len(raw)} bytes, expected {expected_elems * 2}"
        )
    arr = array.array("H")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def encode_ids_u16(vals: Sequence[int]) -> str:
    arr = array.array("H", vals)
    if sys.byteorder != "little":
        arr.byteswap()
    return base64.b64encode(arr.tobytes()).decode("ascii")


def parse_path_arg(arg: str) -> tuple[Path, str | None]:
    """`path` or `path:TAG` (a tag holds no `/`; an existing path is taken whole)."""
    if not Path(arg).exists() and ":" in arg:
        path, tag = arg.rsplit(":", 1)
        if tag and "/" not in tag:
            return Path(path), tag
    return Path(arg), None


def load_routes(paths: Sequence[Path | tuple[Path, str | None]]) -> list[RouteTrace]:
    traces: list[RouteTrace] = []
    seen: dict[tuple[str, str, str, str], bytes] = {}
    for entry in paths:
        path, tag = entry if isinstance(entry, tuple) else (entry, None)
        prefix = f"{tag}/" if tag else ""
        with path.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                n_layers = int(rec.get("n_layers", DEFAULT_N_LAYERS))
                topk = int(rec.get("topk", DEFAULT_TOPK))
                steps = [
                    StepMeta(rows=int(s["rows"]), accepted=s.get("accepted"))
                    for s in rec["steps"]
                ]
                total_rows = sum(s.rows for s in steps)
                ids = decode_ids_u16(rec["ids_b64"], total_rows * n_layers * topk)
                prompt_id = prefix + str(rec["id"])
                set_name = prefix + str(rec["set"])
                key = (
                    prompt_id,
                    set_name,
                    str(rec["config"]),
                    str(rec["kind"]),
                )
                raw_bytes = ids.tobytes()
                if key in seen:
                    if seen[key] != raw_bytes:
                        raise ValueError(
                            f"{path}:{lineno}: duplicate key {key} disagrees with earlier rank/file "
                            "(tag the file as PATH:TAG to pool reused ids)"
                        )
                    continue
                seen[key] = raw_bytes
                traces.append(
                    RouteTrace(
                        prompt_id=prompt_id,
                        set_name=set_name,
                        config=str(rec["config"]),
                        rank=int(rec["rank"]),
                        kind=str(rec["kind"]),
                        n_layers=n_layers,
                        topk=topk,
                        steps=steps,
                        ids=ids,
                    )
                )
    return traces


def percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    h = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(h))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (h - lo) * (sorted_vals[hi] - sorted_vals[lo])


def summarize_counts(counts: Sequence[int]) -> dict[str, float]:
    if not counts:
        return {"n": 0, "mean": float("nan"), "p10": float("nan"), "p90": float("nan")}
    s = sorted(float(c) for c in counts)
    return {
        "n": len(s),
        "mean": sum(s) / len(s),
        "p10": percentile(s, 10.0),
        "p90": percentile(s, 90.0),
    }


def uniform_expected_distinct(n_experts: int, topk: int, rows: int) -> float:
    """Exact E[distinct experts] for `rows` independent uniform top-k draws without replacement."""
    return n_experts * (1.0 - ((n_experts - topk) / n_experts) ** rows)


def zipf_expected_distinct(
    n_experts: int,
    topk: int,
    rows_list: Sequence[int],
    exponent: float,
    samples: int = 2000,
    seed: int = 12345,
) -> dict[int, float]:
    """Monte Carlo E[distinct] when each row draws `topk` distinct experts ~ Zipf(exponent)."""
    rng = random.Random(seed)
    weights = [1.0 / ((i + 1) ** exponent) for i in range(n_experts)]
    max_r = max(rows_list)
    totals = {r: 0 for r in rows_list}
    # Weighted sampling without replacement via Efraimidis-Spirakis keys: u^(1/w),
    # equivalently log(u)/w (larger is selected).
    inv_w = [1.0 / w for w in weights]
    for _ in range(samples):
        union: set[int] = set()
        for r in range(1, max_r + 1):
            # Pick topk largest log(u) / w
            scored = [
                (math.log(rng.random() or 1e-300) * inv_w[i], i)
                for i in range(n_experts)
            ]
            scored.sort(reverse=True)
            for _, idx in scored[:topk]:
                union.add(idx)
            if r in totals:
                totals[r] += len(union)
    return {r: totals[r] / samples for r in rows_list}


def routed_gb(
    distinct: float, n_layers: int, mb_per_expert: float
) -> float:
    return distinct * mb_per_expert * n_layers / 1000.0


def analyze_independent(
    traces: Sequence[RouteTrace],
    batches: Sequence[int],
    samples: int,
    seed: int,
) -> dict[int, dict]:
    """Distinct experts per layer for B independent sequences at aligned decode steps."""
    if not traces:
        return {}
    n_layers = traces[0].n_layers
    rng = random.Random(seed)
    out: dict[int, dict] = {}
    for b in batches:
        if len(traces) < b:
            continue
        per_layer_counts: list[list[int]] = [[] for _ in range(n_layers)]
        # Pre-filter tuples with >= 1 common step
        valid_draws = 0
        attempts = 0
        max_attempts = samples * 5
        while valid_draws < samples and attempts < max_attempts:
            attempts += 1
            chosen = rng.sample(traces, b)
            min_len = min(t.total_rows for t in chosen)
            if min_len <= 0:
                continue
            step = rng.randrange(min_len)
            valid_draws += 1
            for l in range(n_layers):
                s: set[int] = set()
                for t in chosen:
                    s.update(t.row_layer_slice(step, l))
                per_layer_counts[l].append(len(s))
        if valid_draws == 0:
            continue
        per_layer = [summarize_counts(c) for c in per_layer_counts]
        out[b] = {
            "samples": valid_draws,
            "mean": sum(x["mean"] for x in per_layer) / n_layers,
            "p10": sum(x["p10"] for x in per_layer) / n_layers,
            "p90": sum(x["p90"] for x in per_layer) / n_layers,
            "per_layer": per_layer,
        }
    return out


def analyze_adjacent_plain(
    traces: Sequence[RouteTrace],
    rows_list: Sequence[int],
) -> dict[int, dict]:
    """Distinct experts per layer for R consecutive steps of one plain decode sequence."""
    if not traces:
        return {}
    n_layers = traces[0].n_layers
    out: dict[int, dict] = {}
    for r in rows_list:
        per_layer_counts: list[list[int]] = [[] for _ in range(n_layers)]
        for t in traces:
            n = t.total_rows
            if n < r:
                continue
            for start in range(n - r + 1):
                for l in range(n_layers):
                    s: set[int] = set()
                    for dt in range(r):
                        s.update(t.row_layer_slice(start + dt, l))
                    per_layer_counts[l].append(len(s))
        if not per_layer_counts[0]:
            continue
        per_layer = [summarize_counts(c) for c in per_layer_counts]
        out[r] = {
            "windows": len(per_layer_counts[0]),
            "mean": sum(x["mean"] for x in per_layer) / n_layers,
            "p10": sum(x["p10"] for x in per_layer) / n_layers,
            "p90": sum(x["p90"] for x in per_layer) / n_layers,
            "per_layer": per_layer,
        }
    return out


def analyze_verify_blocks(
    traces: Sequence[RouteTrace],
) -> tuple[dict[int, dict], dict[int, dict]]:
    """Distinct experts per layer for actual DSpark verify blocks (all R rows, and accepted+1 rows)."""
    if not traces:
        return {}, {}
    n_layers = traces[0].n_layers
    by_r: dict[int, list[list[int]]] = defaultdict(lambda: [[] for _ in range(n_layers)])
    by_acc: dict[int, list[list[int]]] = defaultdict(
        lambda: [[] for _ in range(n_layers)]
    )
    for t in traces:
        row_off = 0
        for st in t.steps:
            r = st.rows
            if r >= 2:
                for l in range(n_layers):
                    s_all: set[int] = set()
                    for dt in range(r):
                        s_all.update(t.row_layer_slice(row_off + dt, l))
                    by_r[r][l].append(len(s_all))
                    if st.accepted is not None:
                        kept = min(st.accepted + 1, r)
                        s_acc: set[int] = set()
                        for dt in range(kept):
                            s_acc.update(t.row_layer_slice(row_off + dt, l))
                        by_acc[kept][l].append(len(s_acc))
            row_off += r

    def pack(bucket: dict[int, list[list[int]]]) -> dict[int, dict]:
        res: dict[int, dict] = {}
        for r in sorted(bucket):
            per_layer = [summarize_counts(c) for c in bucket[r]]
            res[r] = {
                "blocks": len(bucket[r][0]),
                "mean": sum(x["mean"] for x in per_layer) / n_layers,
                "p10": sum(x["p10"] for x in per_layer) / n_layers,
                "p90": sum(x["p90"] for x in per_layer) / n_layers,
                "per_layer": per_layer,
            }
        return res

    return pack(by_r), pack(by_acc)


def verify_blocks_of(t: RouteTrace) -> list[tuple[int, int, int]]:
    """A verify trace's blocks of >= 2 rows: (first row, rows, kept = accepted+1 or all rows)."""
    out = []
    row_off = 0
    for st in t.steps:
        if st.rows >= 2:
            kept = st.rows if st.accepted is None else min(st.accepted + 1, st.rows)
            out.append((row_off, st.rows, kept))
        row_off += st.rows
    return out


def _union_per_layer(
    picks: Sequence[tuple[RouteTrace, int, int]], n_layers: int
) -> list[int]:
    """Distinct experts per layer over the rows [start, start + rows) of each (trace, start, rows)."""
    counts = []
    for l in range(n_layers):
        s: set[int] = set()
        for t, start, rows in picks:
            for dt in range(rows):
                s.update(t.row_layer_slice(start + dt, l))
        counts.append(len(s))
    return counts


def _pack_layers(per_layer_counts: list[list[int]], n_layers: int) -> dict:
    per_layer = [summarize_counts(c) for c in per_layer_counts]
    return {
        "mean": sum(x["mean"] for x in per_layer) / n_layers,
        "p10": sum(x["p10"] for x in per_layer) / n_layers,
        "p90": sum(x["p90"] for x in per_layer) / n_layers,
    }


def analyze_union_verify(
    traces: Sequence[RouteTrace],
    batches: Sequence[int],
    samples: int,
    seed: int,
) -> dict[int, dict]:
    """Batched DSpark from actual verify blocks: B different sequences each contribute one random verify
    block; distinct experts per layer over the union of all their rows, and of their accepted+1 rows."""
    eligible = [(t, verify_blocks_of(t)) for t in traces]
    eligible = [(t, bl) for t, bl in eligible if bl]
    if not eligible:
        return {}
    n_layers = eligible[0][0].n_layers
    rng = random.Random(seed)
    out: dict[int, dict] = {}
    for b in batches:
        if len(eligible) < b:
            continue
        all_counts: list[list[int]] = [[] for _ in range(n_layers)]
        kept_counts: list[list[int]] = [[] for _ in range(n_layers)]
        rows_sum = kept_sum = 0
        for _ in range(samples):
            chosen = rng.sample(eligible, b)
            picks_all = []
            picks_kept = []
            for t, bl in chosen:
                start, rows, kept = rng.choice(bl)
                picks_all.append((t, start, rows))
                picks_kept.append((t, start, kept))
                rows_sum += rows
                kept_sum += kept
            for l, c in enumerate(_union_per_layer(picks_all, n_layers)):
                all_counts[l].append(c)
            for l, c in enumerate(_union_per_layer(picks_kept, n_layers)):
                kept_counts[l].append(c)
        a = _pack_layers(all_counts, n_layers)
        k = _pack_layers(kept_counts, n_layers)
        out[b] = {
            "samples": samples,
            "mean_rows_per_block": rows_sum / (samples * b),
            "mean_kept_per_block": kept_sum / (samples * b),
            "mean_rows_per_step": rows_sum / samples,
            "mean_kept_per_step": kept_sum / samples,
            **a,
            "kept_mean": k["mean"],
            "kept_p10": k["p10"],
            "kept_p90": k["p90"],
        }
    return out


def analyze_union_plain(
    traces: Sequence[RouteTrace],
    batches: Sequence[int],
    rows_list: Sequence[int],
    samples: int,
    seed: int,
) -> dict[int, dict[int, dict]]:
    """Batched speculation proxy from plain decode: B different sequences each contribute a random window of R
    adjacent rows; distinct experts per layer over the union of the B x R rows."""
    if not traces:
        return {}
    n_layers = traces[0].n_layers
    rng = random.Random(seed)
    out: dict[int, dict[int, dict]] = {}
    for b in batches:
        for r in rows_list:
            eligible = [t for t in traces if t.total_rows >= r]
            if len(eligible) < b:
                continue
            counts: list[list[int]] = [[] for _ in range(n_layers)]
            for _ in range(samples):
                picks = [
                    (t, rng.randrange(t.total_rows - r + 1), r) for t in rng.sample(eligible, b)
                ]
                for l, c in enumerate(_union_per_layer(picks, n_layers)):
                    counts[l].append(c)
            out.setdefault(b, {})[r] = {"samples": samples, **_pack_layers(counts, n_layers)}
    return out


def verify_block_stats(traces: Sequence[RouteTrace]) -> dict[str, dict]:
    """Per set (and `all`): verify blocks, mean rows per block, mean accepted+1 (tokens per cycle)."""
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for t in traces:
        for _, rows, kept in verify_blocks_of(t):
            for name in (t.set_name, "all"):
                acc[name][0] += 1
                acc[name][1] += rows
                acc[name][2] += kept
    return {
        name: {"blocks": n, "mean_rows": rows / n, "mean_kept": kept / n}
        for name, (n, rows, kept) in sorted(acc.items())
        if n
    }


def gini(values: Sequence[int]) -> float:
    n = len(values)
    total = sum(values)
    if n == 0 or total == 0:
        return 0.0
    s = sorted(values)
    cum = 0.0
    for i, v in enumerate(s, 1):
        cum += (2 * i - n - 1) * v
    return cum / (n * total)


def analyze_popularity(
    traces: Sequence[RouteTrace],
    n_experts: int,
    batches: Sequence[int],
) -> dict:
    """Expert selection frequency, entropy, Gini, top-k share, and empirical-marginal E[distinct]."""
    if not traces:
        return {}
    n_layers = traces[0].n_layers
    topk = traces[0].topk
    counts = [[0] * n_experts for _ in range(n_layers)]
    total_rows = 0
    for t in traces:
        n = t.total_rows
        total_rows += n
        for row in range(n):
            for l in range(n_layers):
                for eid in t.row_layer_slice(row, l):
                    if 0 <= eid < n_experts:
                        counts[l][eid] += 1

    per_layer = []
    emp_marginal_by_b: dict[int, list[float]] = {b: [] for b in batches}
    top10_n = max(1, int(round(n_experts * 0.10)))
    top20_n = max(1, int(round(n_experts * 0.20)))
    for l in range(n_layers):
        c = counts[l]
        total_sel = sum(c)
        active = sum(1 for v in c if v > 0)
        if total_sel > 0:
            probs = [v / total_sel for v in c if v > 0]
            entropy = -sum(p * math.log2(p) for p in probs)
            perplexity = 2.0 ** entropy
            desc = sorted(c, reverse=True)
            top10 = sum(desc[:top10_n]) / total_sel
            top20 = sum(desc[:top20_n]) / total_sel
        else:
            entropy = 0.0
            perplexity = 0.0
            top10 = 0.0
            top20 = 0.0
        # Per-row inclusion probability q_i = count_i / total_rows
        for b in batches:
            if total_rows > 0:
                exp_d = sum(1.0 - (1.0 - v / total_rows) ** b for v in c)
            else:
                exp_d = 0.0
            emp_marginal_by_b[b].append(exp_d)
        per_layer.append(
            {
                "layer": l,
                "active": active,
                "entropy_bits": entropy,
                "norm_entropy": entropy / math.log2(n_experts) if n_experts > 1 else 0.0,
                "perplexity": perplexity,
                "gini": gini(c),
                "top10_share": top10,
                "top20_share": top20,
            }
        )

    return {
        "total_rows": total_rows,
        "topk": topk,
        "n_experts": n_experts,
        "mean_active": sum(x["active"] for x in per_layer) / n_layers,
        "mean_norm_entropy": sum(x["norm_entropy"] for x in per_layer) / n_layers,
        "mean_perplexity": sum(x["perplexity"] for x in per_layer) / n_layers,
        "mean_gini": sum(x["gini"] for x in per_layer) / n_layers,
        "mean_top10_share": sum(x["top10_share"] for x in per_layer) / n_layers,
        "mean_top20_share": sum(x["top20_share"] for x in per_layer) / n_layers,
        "empirical_marginal_distinct": {
            b: sum(v) / n_layers for b, v in emp_marginal_by_b.items()
        },
        "per_layer": per_layer,
    }


def analyze_all(
    traces: Sequence[RouteTrace],
    n_experts: int = DEFAULT_N_EXPERTS,
    mb_per_expert: float = DEFAULT_MB_PER_EXPERT,
    samples: int = 1000,
    seed: int = 20261203,
    zipf_s: float = 1.0,
) -> dict:
    if not traces:
        raise ValueError("no route records loaded")
    n_layers = traces[0].n_layers
    topk = traces[0].topk
    for t in traces:
        if t.n_layers != n_layers or t.topk != topk:
            raise ValueError(
                f"mixed dims: ({t.n_layers}, {t.topk}) vs ({n_layers}, {topk})"
            )

    decode_traces = [t for t in traces if t.kind == "decode"]
    verify_traces = [t for t in traces if t.kind == "verify"]

    batches = [1, 2, 4, 6, 8]
    adj_rows = [2, 3, 4, 5, 6, 7, 8]
    union_batches = [2, 4, 6, 8]
    union_rows = [2, 3, 4, 6]

    uniform_b = {b: uniform_expected_distinct(n_experts, topk, b) for b in batches}
    zipf_b = zipf_expected_distinct(
        n_experts, topk, batches, exponent=zipf_s, samples=min(2000, max(500, samples)), seed=seed + 1
    )

    indep_mixed = analyze_independent(decode_traces, batches, samples=samples, seed=seed)
    by_set: dict[str, list[RouteTrace]] = defaultdict(list)
    for t in decode_traces:
        by_set[t.set_name].append(t)
    indep_by_set = {
        s: analyze_independent(ts, batches, samples=samples, seed=seed + i + 10)
        for i, (s, ts) in enumerate(sorted(by_set.items()))
    }

    adj_plain = analyze_adjacent_plain(decode_traces, adj_rows)
    verify_all, verify_acc = analyze_verify_blocks(verify_traces)
    union_verify = analyze_union_verify(verify_traces, batches, samples=samples, seed=seed + 5)
    union_plain = analyze_union_plain(
        decode_traces, union_batches, union_rows, samples=samples, seed=seed + 6
    )
    for d in union_verify.values():
        d["grouped_gb"] = routed_gb(d["mean"], n_layers, mb_per_expert)
        d["kept_grouped_gb"] = routed_gb(d["kept_mean"], n_layers, mb_per_expert)
        d["per_row_gb"] = routed_gb(topk * d["mean_rows_per_step"], n_layers, mb_per_expert)
    for b, by_r in union_plain.items():
        for r, d in by_r.items():
            d["grouped_gb"] = routed_gb(d["mean"], n_layers, mb_per_expert)
            d["per_row_gb"] = routed_gb(topk * b * r, n_layers, mb_per_expert)

    pop_source = decode_traces if decode_traces else verify_traces
    popularity = analyze_popularity(pop_source, n_experts=n_experts, batches=batches)

    def bytes_entry(rows: int, distinct_mean: float) -> dict[str, float]:
        grouped = routed_gb(distinct_mean, n_layers, mb_per_expert)
        per_row = routed_gb(topk * rows, n_layers, mb_per_expert)
        return {
            "rows": rows,
            "distinct_mean": distinct_mean,
            "grouped_gb": grouped,
            "per_row_gb": per_row,
            "savings_pct": 100.0 * (1.0 - grouped / per_row) if per_row > 0 else 0.0,
        }

    routed_bytes = {
        "mb_per_expert": mb_per_expert,
        "n_layers": n_layers,
        "independent_mixed": {
            b: bytes_entry(b, d["mean"]) for b, d in indep_mixed.items()
        },
        "adjacent_plain": {
            r: bytes_entry(r, d["mean"]) for r, d in adj_plain.items()
        },
        "verify_blocks": {
            r: bytes_entry(r, d["mean"]) for r, d in verify_all.items()
        },
    }

    return {
        "meta": {
            "n_decode_traces": len(decode_traces),
            "n_verify_traces": len(verify_traces),
            "sets": {s: len(ts) for s, ts in sorted(by_set.items())},
            "n_layers": n_layers,
            "topk": topk,
            "n_experts": n_experts,
            "mb_per_expert": mb_per_expert,
            "zipf_s": zipf_s,
        },
        "baselines": {
            "uniform": uniform_b,
            f"zipf_{zipf_s:g}": zipf_b,
            "empirical_marginal": popularity.get("empirical_marginal_distinct", {}),
        },
        "independent_mixed": indep_mixed,
        "independent_by_set": indep_by_set,
        "adjacent_plain": adj_plain,
        "verify_blocks": verify_all,
        "verify_accepted_rows": verify_acc,
        "verify_block_stats": verify_block_stats(verify_traces),
        "union_verify": union_verify,
        "union_plain": union_plain,
        "popularity": popularity,
        "routed_bytes": routed_bytes,
    }


def format_report(rep: dict, show_per_layer: bool = False) -> str:
    m = rep["meta"]
    nl = m["n_layers"]
    topk = m["topk"]
    mb = m["mb_per_expert"]
    zipf_key = f"zipf_{m['zipf_s']:g}"
    lines: list[str] = []
    lines.append(
        f"Route overlap summary: {m['n_decode_traces']} decode traces, "
        f"{m['n_verify_traces']} verify traces | "
        f"layers={nl}, topk={topk}, experts={m['n_experts']}, {mb:.2f} MB/expert/rank"
    )
    if m["sets"]:
        sets_str = ", ".join(f"{k}={v}" for k, v in m["sets"].items())
        lines.append(f"Decode sets: {sets_str}")

    # 1. Independent sequences
    indep = rep["independent_mixed"]
    if indep:
        lines.append("")
        lines.append("1. Independent sequences (mixed sets, aligned decode steps):")
        lines.append(
            f"  {'B':>2}  {'mean':>6}  {'p10':>5}  {'p90':>5}  "
            f"{'unif':>5}  {'emp':>5}  {zipf_key:>6}  "
            f"{'grp GB':>7}  {'row GB':>7}  {'save%':>6}"
        )
        for b in sorted(indep):
            d = indep[b]
            u = rep["baselines"]["uniform"][b]
            e = rep["baselines"]["empirical_marginal"].get(b, float("nan"))
            z = rep["baselines"][zipf_key][b]
            rb = rep["routed_bytes"]["independent_mixed"][b]
            lines.append(
                f"  {b:>2}  {d['mean']:>6.2f}  {d['p10']:>5.1f}  {d['p90']:>5.1f}  "
                f"{u:>5.2f}  {e:>5.2f}  {z:>6.2f}  "
                f"{rb['grouped_gb']:>7.3f}  {rb['per_row_gb']:>7.3f}  {rb['savings_pct']:>5.1f}%"
            )

    if rep["independent_by_set"]:
        lines.append("")
        lines.append("   Within-set independent sequences (mean distinct experts/layer):")
        bs_present = sorted({b for s in rep["independent_by_set"].values() for b in s})
        hdr = "  " + f"{'set':<16}" + "".join(f"  {'B=' + str(b):>7}" for b in bs_present)
        lines.append(hdr)
        for s_name, s_data in sorted(rep["independent_by_set"].items()):
            row_str = f"  {s_name:<16}" + "".join(
                f"  {s_data[b]['mean']:>7.2f}" if b in s_data else f"  {'-':>7}"
                for b in bs_present
            )
            lines.append(row_str)

    # 2. Adjacent rows (plain decode windows + DSpark verify blocks)
    adj = rep["adjacent_plain"]
    if adj:
        lines.append("")
        lines.append("2a. Adjacent rows of one sequence (plain decode sliding windows):")
        lines.append(
            f"  {'R':>2}  {'windows':>8}  {'mean':>6}  {'p10':>5}  {'p90':>5}  "
            f"{'grp GB':>7}  {'row GB':>7}  {'save%':>6}"
        )
        for r in sorted(adj):
            d = adj[r]
            rb = rep["routed_bytes"]["adjacent_plain"][r]
            lines.append(
                f"  {r:>2}  {d['windows']:>8}  {d['mean']:>6.2f}  {d['p10']:>5.1f}  {d['p90']:>5.1f}  "
                f"{rb['grouped_gb']:>7.3f}  {rb['per_row_gb']:>7.3f}  {rb['savings_pct']:>5.1f}%"
            )

    ver = rep["verify_blocks"]
    if ver:
        lines.append("")
        lines.append("2b. Actual DSpark verify blocks (all R rows):")
        lines.append(
            f"  {'R':>2}  {'blocks':>8}  {'mean':>6}  {'p10':>5}  {'p90':>5}  "
            f"{'grp GB':>7}  {'row GB':>7}  {'save%':>6}"
        )
        for r in sorted(ver):
            d = ver[r]
            rb = rep["routed_bytes"]["verify_blocks"][r]
            lines.append(
                f"  {r:>2}  {d['blocks']:>8}  {d['mean']:>6.2f}  {d['p10']:>5.1f}  {d['p90']:>5.1f}  "
                f"{rb['grouped_gb']:>7.3f}  {rb['per_row_gb']:>7.3f}  {rb['savings_pct']:>5.1f}%"
            )

    vacc = rep["verify_accepted_rows"]
    if vacc:
        lines.append("")
        lines.append("2c. Actual DSpark verify blocks (accepted+1 rows only):")
        lines.append(f"  {'kept':>4}  {'blocks':>8}  {'mean':>6}  {'p10':>5}  {'p90':>5}")
        for k in sorted(vacc):
            d = vacc[k]
            lines.append(
                f"  {k:>4}  {d['blocks']:>8}  {d['mean']:>6.2f}  {d['p10']:>5.1f}  {d['p90']:>5.1f}"
            )

    vstats = rep["verify_block_stats"]
    if vstats:
        lines.append("")
        lines.append("2d. DSpark verify blocks per set (rows >= 2): mean rows, mean accepted+1 (tokens per cycle):")
        lines.append(f"  {'set':<20}  {'blocks':>7}  {'rows':>6}  {'acc+1':>6}")
        for s_name, d in vstats.items():
            lines.append(
                f"  {s_name:<20}  {d['blocks']:>7}  {d['mean_rows']:>6.2f}  {d['mean_kept']:>6.2f}"
            )

    uv = rep["union_verify"]
    if uv:
        lines.append("")
        lines.append(
            "2e. Batched DSpark (union): B different sequences, one actual verify block each "
            "(distinct experts/layer):"
        )
        lines.append(
            f"  {'B':>2}  {'rows/blk':>8}  {'acc+1':>6}  {'mean':>6}  {'p10':>5}  {'p90':>5}  "
            f"{'grp GB':>7}  {'row GB':>7}  {'kept mean':>9}  {'kept p10':>8}  {'kept p90':>8}  {'kept GB':>7}"
        )
        for b in sorted(uv):
            d = uv[b]
            lines.append(
                f"  {b:>2}  {d['mean_rows_per_block']:>8.2f}  {d['mean_kept_per_block']:>6.2f}  "
                f"{d['mean']:>6.2f}  {d['p10']:>5.1f}  {d['p90']:>5.1f}  "
                f"{d['grouped_gb']:>7.3f}  {d['per_row_gb']:>7.3f}  "
                f"{d['kept_mean']:>9.2f}  {d['kept_p10']:>8.1f}  {d['kept_p90']:>8.1f}  {d['kept_grouped_gb']:>7.3f}"
            )

    up = rep["union_plain"]
    if up:
        lines.append("")
        lines.append(
            "2f. Batched union from plain decode: B different sequences x R adjacent rows each "
            "(distinct experts/layer):"
        )
        lines.append(
            f"  {'B':>2}  {'R':>2}  {'mean':>6}  {'p10':>5}  {'p90':>5}  {'grp GB':>7}  {'row GB':>7}  {'save%':>6}"
        )
        for b in sorted(up):
            for r in sorted(up[b]):
                d = up[b][r]
                save = 100.0 * (1.0 - d["grouped_gb"] / d["per_row_gb"])
                lines.append(
                    f"  {b:>2}  {r:>2}  {d['mean']:>6.2f}  {d['p10']:>5.1f}  {d['p90']:>5.1f}  "
                    f"{d['grouped_gb']:>7.3f}  {d['per_row_gb']:>7.3f}  {save:>5.1f}%"
                )

    # 3. Popularity
    pop = rep["popularity"]
    if pop:
        lines.append("")
        lines.append(
            f"3. Expert popularity (over {pop['total_rows']} rows, mean across {nl} layers):"
        )
        lines.append(
            f"  active={pop['mean_active']:.1f}/{m['n_experts']}  "
            f"norm_H={pop['mean_norm_entropy']:.3f}  "
            f"perplexity={pop['mean_perplexity']:.1f}  "
            f"gini={pop['mean_gini']:.3f}  "
            f"top10%={100.0 * pop['mean_top10_share']:.1f}%  "
            f"top20%={100.0 * pop['mean_top20_share']:.1f}%"
        )

    if show_per_layer and pop:
        lines.append("")
        lines.append("Per-layer breakdown:")
        has_b6 = 6 in indep
        has_adj6 = 6 in adj
        hdr = f"  {'L':>2}  {'act':>4}  {'gini':>5}  {'top10%':>6}"
        if has_b6:
            hdr += f"  {'B=6':>6}"
        if has_adj6:
            hdr += f"  {'adj6':>6}"
        lines.append(hdr)
        for l in range(nl):
            pl = pop["per_layer"][l]
            row_s = (
                f"  {l:>2}  {pl['active']:>4}  {pl['gini']:>5.3f}  "
                f"{100.0 * pl['top10_share']:>5.1f}%"
            )
            if has_b6:
                row_s += f"  {indep[6]['per_layer'][l]['mean']:>6.2f}"
            if has_adj6:
                row_s += f"  {adj[6]['per_layer'][l]['mean']:>6.2f}"
            lines.append(row_s)

    return "\n".join(lines)


def _write_synth_jsonl(path: Path, records: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def run_self_test() -> None:
    n_layers = 4
    topk = 6
    n_experts = DEFAULT_N_EXPERTS

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)

        # Case 1: Identical routing across all sequences and steps -> distinct == topk everywhere.
        p1 = td / "identical.jsonl"
        recs1 = []
        for idx in range(10):
            steps = [{"rows": 1} for _ in range(12)]
            vals = [e for _ in range(12) for _ in range(n_layers) for e in range(topk)]
            recs1.append(
                {
                    "id": f"id-{idx}",
                    "set": "s0",
                    "config": "leo",
                    "rank": 0,
                    "kind": "decode",
                    "n_layers": n_layers,
                    "topk": topk,
                    "steps": steps,
                    "ids_b64": encode_ids_u16(vals),
                }
            )
        _write_synth_jsonl(p1, recs1)
        rep1 = analyze_all(load_routes([p1]), n_experts=n_experts, samples=200, seed=1)
        for b in (1, 2, 4, 6, 8):
            assert abs(rep1["independent_mixed"][b]["mean"] - topk) < 1e-9
        for r in range(2, 9):
            assert abs(rep1["adjacent_plain"][r]["mean"] - topk) < 1e-9
        want_gb = routed_gb(topk, n_layers, DEFAULT_MB_PER_EXPERT)
        assert abs(rep1["routed_bytes"]["independent_mixed"][6]["grouped_gb"] - want_gb) < 1e-9

        # Case 2: Disjoint experts per prompt (constant over time within each prompt)
        # -> B independent sequences have 6*B distinct, R adjacent steps have 6 distinct.
        p2 = td / "disjoint.jsonl"
        recs2 = []
        for idx in range(10):
            base = idx * topk
            steps = [{"rows": 1} for _ in range(10)]
            vals = [base + e for _ in range(10) for _ in range(n_layers) for e in range(topk)]
            recs2.append(
                {
                    "id": f"disj-{idx}",
                    "set": "s0" if idx < 5 else "s1",
                    "config": "leo",
                    "rank": 0,
                    "kind": "decode",
                    "n_layers": n_layers,
                    "topk": topk,
                    "steps": steps,
                    "ids_b64": encode_ids_u16(vals),
                }
            )
        _write_synth_jsonl(p2, recs2)
        rep2 = analyze_all(load_routes([p2]), n_experts=n_experts, samples=200, seed=2)
        for b in (1, 2, 4, 6, 8):
            assert abs(rep2["independent_mixed"][b]["mean"] - topk * b) < 1e-9
            assert abs(rep2["routed_bytes"]["independent_mixed"][b]["savings_pct"]) < 1e-9
        for r in range(2, 9):
            assert abs(rep2["adjacent_plain"][r]["mean"] - topk) < 1e-9

        # Case 3: Uniform random routing -> matches analytical N*(1 - ((N-k)/N)^B).
        p3 = td / "uniform.jsonl"
        rng = random.Random(42)
        recs3 = []
        for idx in range(24):
            n_steps = 20
            steps = [{"rows": 1} for _ in range(n_steps)]
            vals = []
            for _ in range(n_steps * n_layers):
                vals.extend(rng.sample(range(n_experts), topk))
            recs3.append(
                {
                    "id": f"unif-{idx}",
                    "set": "u",
                    "config": "leo",
                    "rank": 0,
                    "kind": "decode",
                    "n_layers": n_layers,
                    "topk": topk,
                    "steps": steps,
                    "ids_b64": encode_ids_u16(vals),
                }
            )
        _write_synth_jsonl(p3, recs3)
        rep3 = analyze_all(load_routes([p3]), n_experts=n_experts, samples=800, seed=3)
        for b in (2, 4, 6, 8):
            got = rep3["independent_mixed"][b]["mean"]
            want = uniform_expected_distinct(n_experts, topk, b)
            assert abs(got - want) / want < 0.03, f"B={b}: got {got:.2f}, want {want:.2f}"
        # Check the reference uniform numbers for N=384, k=6
        assert abs(uniform_expected_distinct(384, 6, 1) - 6.0) < 1e-6
        assert abs(uniform_expected_distinct(384, 6, 2) - 11.91) < 0.02
        assert abs(uniform_expected_distinct(384, 6, 4) - 23.44) < 0.02
        assert abs(uniform_expected_distinct(384, 6, 8) - 45.45) < 0.02

        # Case 4: Verify blocks with activation step + accepted rows, and rank deduplication.
        p4 = td / "verify.jsonl"
        # Activation step (rows=1) + verify block (rows=6, accepted=2 -> kept=3 rows):
        # rows 0..2 share experts [0..5], rows 3..5 use [6..11] -> all 6 rows have 12 distinct,
        # accepted+1 (3 rows) have 6 distinct.
        v_vals = []
        # activation row
        for _ in range(n_layers):
            v_vals.extend(range(6))
        # verify block 6 rows
        for r in range(6):
            base = 0 if r < 3 else 6
            for _ in range(n_layers):
                v_vals.extend(range(base, base + 6))
        vrec0 = {
            "id": "v-0",
            "set": "code",
            "config": "leo@d5",
            "rank": 0,
            "kind": "verify",
            "n_layers": n_layers,
            "topk": topk,
            "steps": [{"rows": 1}, {"rows": 6, "accepted": 2}],
            "ids_b64": encode_ids_u16(v_vals),
        }
        vrec1 = dict(vrec0, rank=1)
        _write_synth_jsonl(p4, [vrec0, vrec1])
        traces4 = load_routes([p4])
        assert len(traces4) == 1, "identical rank-0 and rank-1 records should deduplicate"
        rep4 = analyze_all(traces4, n_experts=n_experts, samples=100, seed=4)
        assert abs(rep4["verify_blocks"][6]["mean"] - 12.0) < 1e-9
        assert abs(rep4["verify_accepted_rows"][3]["mean"] - 6.0) < 1e-9
        # Formatting smoke test
        txt = format_report(rep3, show_per_layer=True)
        assert "Independent sequences" in txt
        assert "Per-layer breakdown" in txt

        # Case 5: union mode. Disjoint prompts: B sequences x R rows -> 6*B; identical -> 6.
        for b in (2, 4, 6, 8):
            for r in (2, 3, 4, 6):
                assert abs(rep2["union_plain"][b][r]["mean"] - topk * b) < 1e-9
                assert abs(rep1["union_plain"][b][r]["mean"] - topk) < 1e-9
                want = routed_gb(topk * b * r, n_layers, DEFAULT_MB_PER_EXPERT)
                assert abs(rep2["union_plain"][b][r]["per_row_gb"] - want) < 1e-9
        # Two verify sequences with disjoint experts, each like case 4 (shifted by 12 per sequence):
        # the union of both blocks has 24 distinct, of their accepted+1 rows 12.
        def verify_rec(idx: int, shift: int) -> dict:
            vals = []
            for _ in range(n_layers):
                vals.extend(range(shift, shift + 6))
            for r in range(6):
                base = shift + (0 if r < 3 else 6)
                for _ in range(n_layers):
                    vals.extend(range(base, base + 6))
            return dict(vrec0, id=f"v-{idx}", ids_b64=encode_ids_u16(vals))

        p5 = td / "verify2.jsonl"
        _write_synth_jsonl(p5, [verify_rec(0, 0), verify_rec(1, 12)])
        rep5 = analyze_all(load_routes([p5]), n_experts=n_experts, samples=50, seed=5)
        u2 = rep5["union_verify"][2]
        assert abs(u2["mean"] - 24.0) < 1e-9 and abs(u2["kept_mean"] - 12.0) < 1e-9
        assert abs(u2["mean_rows_per_block"] - 6.0) < 1e-9
        assert abs(u2["mean_kept_per_block"] - 3.0) < 1e-9
        assert abs(u2["per_row_gb"] - routed_gb(topk * 12, n_layers, DEFAULT_MB_PER_EXPERT)) < 1e-9
        assert abs(rep5["union_verify"][1]["mean"] - 12.0) < 1e-9
        st = rep5["verify_block_stats"]["all"]
        assert st["blocks"] == 2 and st["mean_rows"] == 6.0 and st["mean_kept"] == 3.0

        # Case 6: tags. The same ids with other experts clash untagged and pool when tagged.
        p6 = td / "verify2-other.jsonl"
        _write_synth_jsonl(p6, [verify_rec(0, 100), verify_rec(1, 200)])
        try:
            load_routes([p5, p6])
            raise AssertionError("reused ids with other routes should be refused untagged")
        except ValueError:
            pass
        assert parse_path_arg(f"{p6}:think") == (p6, "think")
        assert parse_path_arg(str(p6)) == (p6, None)
        tagged = load_routes([(p5, None), parse_path_arg(f"{p6}:think")])
        assert len(tagged) == 4
        assert {t.set_name for t in tagged} == {"code", "think/code"}
        rep6 = analyze_all(tagged, n_experts=n_experts, samples=50, seed=6)
        assert rep6["verify_block_stats"]["think/code"]["blocks"] == 2
        assert abs(rep6["union_verify"][4]["mean"] - 48.0) < 1e-9
        txt5 = format_report(rep6)
        assert "2e. Batched DSpark (union)" in txt5 and "2d." in txt5
        assert "2f. Batched union" in format_report(rep2)

    print("route-overlap.py --self-test: OK (6 cases passed)")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Analyze routed-expert overlap from routes.jsonl."
    )
    ap.add_argument(
        "paths",
        nargs="*",
        type=parse_path_arg,
        help="One or more routes.jsonl files (identical ranks are deduplicated); PATH:TAG prefixes the "
        "file's ids and sets with TAG/, so files that reuse prompt ids pool.",
    )
    ap.add_argument(
        "--experts",
        type=int,
        default=DEFAULT_N_EXPERTS,
        help=f"Total routed experts per layer (default: {DEFAULT_N_EXPERTS}).",
    )
    ap.add_argument(
        "--mb-per-expert",
        type=float,
        default=DEFAULT_MB_PER_EXPERT,
        help=f"MB per routed expert per rank (default: {DEFAULT_MB_PER_EXPERT}).",
    )
    ap.add_argument(
        "--samples",
        type=int,
        default=1000,
        help="Random B-tuples sampled per batch size (default: 1000).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=20261203,
        help="PRNG seed for B-tuple sampling and Zipf baseline.",
    )
    ap.add_argument(
        "--zipf-s",
        type=float,
        default=1.0,
        help="Zipf exponent for baseline comparison (default: 1.0).",
    )
    ap.add_argument(
        "--per-layer",
        action="store_true",
        help="Print the per-layer breakdown table.",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Emit the full analysis as JSON instead of text.",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in synthetic tests and exit.",
    )
    args = ap.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if not args.paths:
        ap.error("provide at least one routes.jsonl path, or --self-test")

    traces = load_routes(args.paths)
    rep = analyze_all(
        traces,
        n_experts=args.experts,
        mb_per_expert=args.mb_per_expert,
        samples=args.samples,
        seed=args.seed,
        zipf_s=args.zipf_s,
    )
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_report(rep, show_per_layer=args.per_layer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
