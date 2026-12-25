#!/usr/bin/env python3
"""Offline analyzer and adaptive-depth replayer for Leo per-request DSpark cycle logs.

Usage:
  # Analyze one or more serving runs (serve rank logs + http_e2e jsonl):
  tools/dspark-trace.py --run baseline:RUN_DIR:HTTP_JSONL [--run candidate:RUN_DIR:HTTP_JSONL ...]

  # Analyze bench prompts.jsonl directly:
  tools/dspark-trace.py --bench baseline:PROMPTS_JSONL [--bench candidate:PROMPTS_JSONL ...]

  # Replay depth policies over traces (prompts.jsonl or rank0/log): the rule, the rule without the others term,
  # fixed depth K and fixed depth 1, by set; batched traces with the call cost model:
  tools/dspark-trace.py --replay TRACE_FILE [TRACE_FILE ...] [--window 16 --probe-window 8 ...]

A dspark_request trace entry is [depth, R, m, ms, call_rows, streams, others, draft_rows] (the last four: the
step_batch call the cycle ran in: its verify rows, verifying streams, the other streams' tokens, its draft rows);
older 4-field entries are single-stream cycles.

  # Replay a joint verify-width allocation (best response of each stream, the other streams as recorded) against the
  # keep rule over rank logs that carry the per-draft confidences (docs/dspark.md section 5, "Joint width allocation"):
  tools/dspark-trace.py --alloc-replay RANK_LOG [RANK_LOG ...] [--alloc-shift 0.0]

  # Run built-in self-tests:
  tools/dspark-trace.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

# Default per-cycle timings and policy constants, mirrored from crates/leo-model/src/dspark/adapt.rs
D1_CYCLE_MS = 17.9
CYCLE_MS = [20.15, 28.2, 30.3, 31.2, 32.6]  # R = 2, 3, 4, 5, 6
WINDOW = 16
PROBE_WINDOW = 8
PROBE_FIRST = 32
PROBE_MAX = 512
# Batched call cost model (adapt.rs VERIFY_MS0, VERIFY_MS_ROW, DRAFT_MS0, DRAFT_MS_ROW; measured on
# two Macs 2026-12-09): the verify linear in the call's rows N (the fixed cost spread over 32 rows past one block),
# the draft pass linear in its rows (with the faster batched draft; see adapt.rs).
VERIFY_MS0 = 18.134
VERIFY_MS_ROW = 1.3913
DRAFT_MS0 = 2.641
DRAFT_MS_ROW = 0.1767
MAX_BATCH_ROWS = 32  # verify::batch::MAX_BATCH_ROWS
# The keep rule's acceptance fit (draft.rs KEEP_FIT): P(draft j accepted | j - 1 accepted) = sigmoid(b0 + b1 lp +
# b2 log(1 - e^lp)) of the draft's top log-probability lp.
KEEP_FIT = (-0.2948, 0.9149, -0.6451)
REPLAY_VARIANTS = ("rule", "no_others", "fixed_k", "fixed_1")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def cycle_fields(c: list[Any]) -> dict[str, Any]:
    """A trace entry's fields; a 4-field (older) entry is a single-stream cycle."""
    d, r, m = int(c[0]), int(c[1]), int(c[2])
    ms = float(c[3]) if len(c) > 3 and c[3] is not None else 0.0
    if len(c) >= 8:
        call_rows, streams, others, draft_rows = (int(x) for x in c[4:8])
    else:
        call_rows, streams, others, draft_rows = r, 1, 0, d
    return {
        "depth": d,
        "rows": r,
        "m": m,
        "ms": ms,
        "call_rows": call_rows,
        "streams": streams,
        "others": others,
        "draft_rows": draft_rows,
    }


def verify_ms(n: int, verify: tuple[float, float] = (VERIFY_MS0, VERIFY_MS_ROW)) -> float:
    """adapt.rs verify_ms: modeled verify time of a call of n rows."""
    blocks = max(float(n) / float(MAX_BATCH_ROWS), 1.0)
    return verify[0] * blocks + verify[1] * float(n)


def draft_ms(rows: int, draft: tuple[float, float] = (DRAFT_MS0, DRAFT_MS_ROW)) -> float:
    """adapt.rs draft_ms: modeled batched draft pass."""
    return draft[0] + draft[1] * float(rows)


def call_ms_n(n: int, draft_rows: int, **model: Any) -> float:
    """Modeled time of one batched call of n verify rows, ms (adapt.rs call_ms)."""
    v = model.get("verify", (VERIFY_MS0, VERIFY_MS_ROW))
    d = model.get("draft", (DRAFT_MS0, DRAFT_MS_ROW))
    return verify_ms(n, v) + draft_ms(draft_rows, d)


def call_ms(rows: list[int], draft_rows: int, **model: Any) -> float:
    """adapt.rs call_ms over the streams' verify rows."""
    return call_ms_n(sum(rows), draft_rows, **model)


def call_inputs(call: list[tuple[int, int, int]], **model: Any) -> list[tuple[float, float]]:
    """adapt.rs call_inputs: per stream (rows, accepted, depth) of a call of >= 2 streams -> (cost, others)."""
    rows = [c[0] for c in call]
    draft = sum(c[2] for c in call)
    tokens = sum(c[1] + 1 for c in call)
    t = call_ms(rows, draft, **model)
    out = []
    for i, (_, acc, depth) in enumerate(call):
        alt = list(rows)
        alt[i] = 2
        out.append((t / call_ms(alt, draft + 1 - depth, **model), float(tokens - (acc + 1))))
    return out

def keep_accept(lp: float, shift: float = 0.0) -> float:
    """The keep rule's acceptance estimate of one draft from its top log-probability (draft.rs `draft_keep`), plus
    `shift`, capped at 1."""
    lp = min(lp, -1e-6)
    z = KEEP_FIT[0] + KEEP_FIT[1] * lp + KEEP_FIT[2] * math.log1p(-math.exp(lp))
    return min(1.0, 1.0 / (1.0 + math.exp(-z)) + shift)


def survivals(conf: list[float], shift: float = 0.0) -> list[float]:
    """P(at least j drafts accepted) for j = 1 ... len(conf): the cumulative product of the acceptance estimates."""
    out: list[float] = []
    p = 1.0
    for lp in conf:
        p *= keep_accept(lp, shift)
        out.append(p)
    return out


def best_width(
    surv: list[float], others: float, other_rows: int, draft_rows: int, **model: Any
) -> int:
    """The number of drafts K (1 ... len(surv)) one stream verifies to maximize the call's expected tokens per modeled
    ms with the other streams as given: (others + 1 + Σ_{j<=K} surv_j) / call_ms(other_rows + K + 1, draft_rows).
    The first K on a tie (the fewer rows). With every stream choosing so, the widths are the joint optimum: a row is
    worth its cost where its survival exceeds (the call's tokens per ms) × (one row's ms)."""
    best_k, best_v = 1, -1.0
    for k in range(1, len(surv) + 1):
        v = (others + 1.0 + sum(surv[:k])) / call_ms_n(other_rows + k + 1, draft_rows, **model)
        if v > best_v * (1.0 + 1e-12):
            best_k, best_v = k, v
    return best_k


def alloc_replay(
    requests: list[dict[str, Any]], shift: float = 0.0, **model: Any
) -> dict[int, dict[str, float]]:
    """Per call size B: the batched depth-K cycles of `requests` (rank-log dspark_request records with conf) under the
    keep rule as recorded and under `best_width`, narrowing only (a recorded cycle has confidences for the drafts it
    verified, none beyond its keep count; the others as the mean tokens the other streams emitted at that B). Tokens
    are min(m, K) + 1 of the recorded cycle (renewal accounting: what a narrower cycle leaves is drafted again by the
    next one), time is the modeled call time over its streams less the whole saving of the rows it does not verify. Returns tokens, ms, n and narrowed cycles per B and
    policy ("keep", "alloc")."""
    cycles: list[tuple[dict[str, Any], list[float]]] = []
    for req in requests:
        for c, conf in zip(req.get("trace", []), req.get("conf", [])):
            f = cycle_fields(c)
            if (
                f["streams"] >= 2
                and f["depth"] >= 2
                and f["rows"] >= 2
                and len(conf) == f["rows"] - 1
                and all(x is not None for x in conf)
            ):
                cycles.append((f, [float(x) for x in conf]))
    seen: dict[int, list[int]] = defaultdict(list)
    for f, _ in cycles:
        seen[f["streams"]].append(f["others"])
    mean_others = {b: statistics.fmean(v) for b, v in seen.items()}
    out: dict[int, dict[str, float]] = {}
    for f, conf in cycles:
        b, k = f["streams"], f["rows"] - 1
        w = best_width(survivals(conf, shift), mean_others[b], f["call_rows"] - f["rows"], f["draft_rows"], **model)
        cell = out.setdefault(b, defaultdict(float))
        for name, width in (("keep", k), ("alloc", w)):
            cell[f"{name}_tokens"] += min(f["m"], width) + 1
            # the call's time shared by its streams, less the whole saving of this stream's rows not verified (the
            # call is shared wall time: all streams narrowing save the sum of their rows)
            whole = call_ms_n(f["call_rows"], f["draft_rows"], **model)
            cell[f"{name}_ms"] += whole / b - (whole - call_ms_n(f["call_rows"] - k + width, f["draft_rows"], **model))
        cell["n"] += 1
        cell["narrowed"] += w < k
    return out


def parse_json_events(path: Path, event_name: str) -> list[dict[str, Any]]:
    """Extract all JSON object lines with obj.get('event') == event_name from a log/jsonl file."""
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = strip_ansi(raw).strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("event") == event_name:
                out.append(obj)
    return out


def parse_dspark_requests(log_path: Path) -> list[dict[str, Any]]:
    return parse_json_events(log_path, "dspark_request")


def parse_sampled_speed(http_jsonl: Path) -> list[dict[str, Any]]:
    return parse_json_events(http_jsonl, "sampled-speed")


def adaptive_only(req: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """`req` without the cycles whose block was drafted by dspark::survival, and how many those were: the adaptive depth
    and the keep rule replayed here neither ruled nor saw them. In a rank log they have a confidence-head row; a context
    copy of that rule has no confidences either and is 4 deep (drafted alone) or 3 (in a group), which no cycle of the
    adaptive depth at d5 is."""
    trace = req.get("trace", [])
    if req.get("rule") == "survival":
        rows = zip(trace, req["conf"], req["head"])
        left = [bool(head) or (c[0] in (3, 4) and not conf) for c, conf, head in rows]
    else:
        left = [str(req.get("config", "")).endswith("@d5") and c[0] in (3, 4) for c in trace]
    kept = {n: [x for x, out in zip(req[n], left) if not out] for n in ("trace", "conf", "head") if n in req}
    return {**req, **kept}, sum(left)


def report_left_out(name: str, n: int) -> None:
    if n:
        print(f"  {name}: left out {n} cycles whose blocks were drafted by another rule (survival)")


def parse_bench_prompts(prompts_jsonl: Path) -> list[dict[str, Any]]:
    """Parse bench prompts.jsonl records into normalized request dicts."""
    out: list[dict[str, Any]] = []
    with prompts_jsonl.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            dspark = obj.get("dspark")
            if not dspark:
                continue
            steps = dspark.get("steps", [])
            depths = dspark.get("depths", [])
            trace = []
            for i, step in enumerate(steps):
                r, m, ms = step[0], step[1], step[2]
                d = depths[i] if i < len(depths) else 5
                trace.append([d, r, m, ms if ms is not None else 0.0])
            out.append(
                {
                    "id": str(obj.get("id", "")),
                    "set": obj.get("set", "unknown"),
                    "config": obj.get("config", ""),
                    "tokens": len(obj.get("tokens", [])),
                    "sampling": obj.get("sampling"),
                    "trace": trace,
                }
            )
    return out


def check_rank_agreement(
    r0_reqs: list[dict[str, Any]], r1_reqs: list[dict[str, Any]]
) -> tuple[bool, list[str]]:
    """Check that rank 0 and rank 1 agree on request count, tokens, and (depth, R, m) per cycle."""
    errs: list[str] = []
    if len(r0_reqs) != len(r1_reqs):
        errs.append(f"request count mismatch: rank0={len(r0_reqs)} rank1={len(r1_reqs)}")
    for i, (a, b) in enumerate(zip(r0_reqs, r1_reqs)):
        if a.get("tokens") != b.get("tokens"):
            errs.append(
                f"req[{i}] tokens mismatch: rank0={a.get('tokens')} rank1={b.get('tokens')}"
            )
        ta, tb = a.get("trace", []), b.get("trace", [])
        if len(ta) != len(tb):
            errs.append(f"req[{i}] cycle count mismatch: rank0={len(ta)} rank1={len(tb)}")
            continue
        for c, (ca, cb) in enumerate(zip(ta, tb)):
            ia = ca[:3] + ca[4:]
            ib = cb[:3] + cb[4:]
            if ia != ib:
                errs.append(
                    f"req[{i}] cycle[{c}] (depth,R,m,call) mismatch: rank0={ia} rank1={ib}"
                )
                break
    return (len(errs) == 0, errs)


@dataclass
class MatchedRequest:
    index: int
    setting: str
    set_name: str
    req_id: str
    seed: int | None
    warmup: bool
    completion_tokens: int
    reasoning_tokens: int
    tok_s_span: float | None
    trace: list[list[Any]]  # [depth, R, m, ms(, call_rows, streams, others, draft_rows)]
    conf: list[list[float]] = field(default_factory=list)


def match_requests(
    rank_reqs: list[dict[str, Any]], speed_events: list[dict[str, Any]]
) -> tuple[list[MatchedRequest], list[str]]:
    """Match sampled-speed events with rank dspark_request records by order and token count."""
    ok_events = [e for e in speed_events if "error" not in e]
    errs: list[str] = []
    if len(rank_reqs) != len(ok_events):
        errs.append(
            f"count mismatch: rank dspark_request={len(rank_reqs)} vs sampled-speed={len(ok_events)}"
        )
    matched: list[MatchedRequest] = []
    for i, (req, ev) in enumerate(zip(rank_reqs, ok_events)):
        comp = int(ev.get("completion_tokens") or ev.get("tokens") or 0)
        req_toks = int(req.get("tokens") or 0)
        trace = req.get("trace", [])
        cycle_toks = sum(int(c[2]) + 1 for c in trace)
        # RankSpec.tokens equals completion_tokens (activation picks + cycle tokens).
        if req_toks != comp and not (comp - 2 <= cycle_toks <= comp):
            errs.append(
                f"req[{i}] ({ev.get('setting')} {ev.get('id')}) token mismatch: "
                f"rank_tokens={req_toks}, cycle_tokens={cycle_toks}, completion_tokens={comp}"
            )
        reasoning = ev.get("reasoning_tokens")
        reasoning_toks = int(reasoning) if isinstance(reasoning, (int, float)) else 0
        matched.append(
            MatchedRequest(
                index=i,
                setting=str(ev.get("setting", "unknown")),
                set_name=str(ev.get("set", "unknown")),
                req_id=str(ev.get("id", "")),
                seed=ev.get("seed"),
                warmup=bool(ev.get("warmup", False)),
                completion_tokens=comp,
                reasoning_tokens=reasoning_toks,
                tok_s_span=ev.get("tok_s_span"),
                trace=trace,
                conf=req.get("conf", []),
            )
        )
    return matched, errs


def split_trace_phases(
    trace: list[list[Any]], completion_tokens: int, reasoning_tokens: int
) -> dict[str, list[list[Any]]]:
    """Split a request's cycle trace into 'all', and (if reasoning_tokens > 0) 'reasoning' and 'answer'."""
    phases: dict[str, list[list[Any]]] = {"all": trace}
    if reasoning_tokens <= 0:
        return phases
    cycle_toks = sum(int(c[2]) + 1 for c in trace)
    pos = max(0, completion_tokens - cycle_toks)  # activation tokens (typically 2)
    reasoning_cycles: list[list[Any]] = []
    answer_cycles: list[list[Any]] = []
    for c in trace:
        emitted = int(c[2]) + 1
        if pos < reasoning_tokens:
            reasoning_cycles.append(c)
        else:
            answer_cycles.append(c)
        pos += emitted
    phases["reasoning"] = reasoning_cycles
    phases["answer"] = answer_cycles
    return phases


def summarize_cycles(
    cycles: list[list[Any]], tok_s_values: list[float] | None = None
) -> dict[str, Any]:
    """Compute tau, mean R, R hist, d1 share, per-(d,R) ms, and pooled ms/tok."""
    n = len(cycles)
    if n == 0:
        return {
            "cycles": 0,
            "tokens": 0,
            "tau": None,
            "tau_se": None,
            "mean_r": None,
            "r_hist": {},
            "d1_share": None,
            "ms_by": {},
            "pooled_ms_per_tok": None,
            "pooled_tok_s": None,
            "served_tok_s_p50": None,
        }
    r_hist: dict[int, int] = defaultdict(int)
    ms_by_raw: dict[str, list[float]] = defaultdict(list)
    toks_per_cycle: list[int] = []
    total_ms = 0.0
    d1_count = 0
    r_sum = 0
    for c in cycles:
        d, r, m, ms = int(c[0]), int(c[1]), int(c[2]), float(c[3])
        r_hist[r] += 1
        if d == 1:
            d1_count += 1
        r_sum += r
        t = m + 1
        toks_per_cycle.append(t)
        if ms > 0.0:
            ms_by_raw[f"d{d}R{r}"].append(ms)
            total_ms += ms

    total_toks = sum(toks_per_cycle)
    tau = total_toks / n
    tau_se = (
        statistics.stdev(toks_per_cycle) / math.sqrt(n) if n > 1 else 0.0
    )
    ms_by = {}
    for k in sorted(ms_by_raw):
        vals = ms_by_raw[k]
        ms_by[k] = {
            "n": len(vals),
            "p50": round(statistics.median(vals), 3),
            "mean": round(statistics.fmean(vals), 3),
        }
    pooled_ms_per_tok = (total_ms / total_toks) if (total_toks > 0 and total_ms > 0.0) else None
    pooled_tok_s = (1000.0 / pooled_ms_per_tok) if pooled_ms_per_tok else None
    served_p50 = (
        round(statistics.median(tok_s_values), 2)
        if tok_s_values
        else None
    )
    return {
        "cycles": n,
        "tokens": total_toks,
        "tau": round(tau, 4),
        "tau_se": round(tau_se, 4),
        "mean_r": round(r_sum / n, 4),
        "r_hist": dict(sorted(r_hist.items())),
        "d1_share": round(d1_count / n, 4),
        "ms_by": ms_by,
        "pooled_ms_per_tok": round(pooled_ms_per_tok, 4) if pooled_ms_per_tok else None,
        "pooled_tok_s": round(pooled_tok_s, 2) if pooled_tok_s else None,
        "served_tok_s_p50": served_p50,
    }


def format_r_hist(r_hist: dict[int, int], total: int) -> str:
    if not total:
        return "-"
    parts = []
    for r in sorted(r_hist):
        pct = 100.0 * r_hist[r] / total
        parts.append(f"R{r}:{r_hist[r]}({pct:.0f}%)")
    return " ".join(parts)


def print_run_report(run_name: str, matched: list[MatchedRequest]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Group matched (non-warmup) requests by (setting, set, phase) and print summary table."""
    counted = [m for m in matched if not m.warmup]
    grouped_cycles: dict[tuple[str, str, str], list[list[Any]]] = defaultdict(list)
    grouped_tok_s: dict[tuple[str, str, str], list[float]] = defaultdict(list)

    for m in counted:
        phases = split_trace_phases(m.trace, m.completion_tokens, m.reasoning_tokens)
        for phase, cycs in phases.items():
            for set_key in (m.set_name, "all"):
                grouped_cycles[(m.setting, set_key, phase)].extend(cycs)
                if phase == "all" and m.tok_s_span is not None:
                    grouped_tok_s[(m.setting, set_key, phase)].append(m.tok_s_span)

    summaries: dict[tuple[str, str, str], dict[str, Any]] = {}
    print(f"\n=== Run: {run_name} ({len(counted)} counted requests) ===")
    header = (
        f"{'setting':<10} {'set':<8} {'phase':<10} {'cyc':>6} {'tau':>6} {'se':>5} "
        f"{'meanR':>6} {'d1%':>5} {'ms/tok':>7} {'pTok/s':>7} {'sTok/s':>7}  R_hist"
    )
    print(header)
    print("-" * len(header))
    for key in sorted(grouped_cycles):
        setting, set_name, phase = key
        s = summarize_cycles(grouped_cycles[key], grouped_tok_s.get(key))
        summaries[key] = s
        if s["cycles"] == 0:
            continue
        d1_pct = f"{100.0 * s['d1_share']:.1f}" if s["d1_share"] is not None else "-"
        ms_t = f"{s['pooled_ms_per_tok']:.3f}" if s["pooled_ms_per_tok"] is not None else "-"
        pt = f"{s['pooled_tok_s']:.1f}" if s["pooled_tok_s"] is not None else "-"
        st = f"{s['served_tok_s_p50']:.1f}" if s["served_tok_s_p50"] is not None else "-"
        print(
            f"{setting:<10} {set_name:<8} {phase:<10} {s['cycles']:>6} "
            f"{s['tau']:>6.3f} {s['tau_se']:>5.3f} {s['mean_r']:>6.3f} "
            f"{d1_pct:>5} {ms_t:>7} {pt:>7} {st:>7}  {format_r_hist(s['r_hist'], s['cycles'])}"
        )

    # Also print pooled per-(d,R) ms across all counted cycles per setting
    print(f"\n  Per-(d,R) cycle ms ({run_name}):")
    by_setting: dict[str, list[list[Any]]] = defaultdict(list)
    for m in counted:
        by_setting[m.setting].extend(m.trace)
    for setting in sorted(by_setting):
        s = summarize_cycles(by_setting[setting])
        cells = "  ".join(
            f"{k}: n={v['n']} p50={v['p50']:.2f} mean={v['mean']:.2f}"
            for k, v in sorted(s["ms_by"].items())
        )
        print(f"    {setting:<10} {cells}")
    pooled = pool_by_call_rows([c for m in counted for c in m.trace])
    if pooled:
        cells = "  ".join(f"N{n}: n={v['n']} p50={v['p50']:.2f}" for n, v in pooled.items())
        print(f"\n  Batched cycle ms by call rows ({run_name}): {cells}")
    return summaries


# ---------------------------------------------------------------------------
# Adapt policy simulator & --replay
# ---------------------------------------------------------------------------


@dataclass
class AdaptConfig:
    k: int = 5
    d1_ms: float = D1_CYCLE_MS
    cycle_ms: list[float] = field(default_factory=lambda: list(CYCLE_MS))
    window: int = WINDOW
    probe_window: int = PROBE_WINDOW
    probe_first: int = PROBE_FIRST
    probe_max: int = PROBE_MAX
    # Optional early-probe knobs (0 = disabled)
    d1_probe_window: int = 0
    d1_probe_thresh: int = 0
    # Batched call cost model
    verify: tuple[float, float] = (VERIFY_MS0, VERIFY_MS_ROW)
    draft: tuple[float, float] = (DRAFT_MS0, DRAFT_MS_ROW)

    def cost(self, rows: int) -> float:
        idx = max(2, min(6, rows)) - 2
        return self.cycle_ms[idx] / self.d1_ms

    def call_ms_n(self, n: int, draft_rows: int) -> float:
        return call_ms_n(n, draft_rows, verify=self.verify, draft=self.draft)


class AdaptSim:
    """Offline port of crates/leo-model/src/dspark/adapt.rs Adapt + Sim (with optional early probe)."""

    def __init__(self, cfg: AdaptConfig):
        self.cfg = cfg
        self.k = cfg.k
        self.depth = cfg.k
        self.block = cfg.k
        self.n = 0
        self.tau = 0.0
        self.cost = 0.0
        self.first = 0.0
        self.others = 0.0
        self.probing = False
        self.period = cfg.probe_first
        self.wait = 0
        self.d1_hits: list[int] = []

    def observe(self, block: int, rows: int, m: int) -> None:
        """A cycle alone: the solo cost table, no other streams."""
        self.observe_batch(block, m, self.cfg.cost(rows), 0.0)

    def observe_batch(self, block: int, m: int, cost: float, others: float) -> None:
        """A cycle at a given cost beside `others` tokens of the other streams of its call (adapt.rs)."""
        if self.k < 2 or block != self.depth:
            return
        if self.depth == 1:
            self.wait -= 1
            early = False
            if self.cfg.d1_probe_window > 0 and self.cfg.d1_probe_thresh > 0:
                self.d1_hits.append(1 if m >= 1 else 0)
                if len(self.d1_hits) > self.cfg.d1_probe_window:
                    self.d1_hits.pop(0)
                if (
                    len(self.d1_hits) == self.cfg.d1_probe_window
                    and sum(self.d1_hits) >= self.cfg.d1_probe_thresh
                ):
                    early = True
            if self.wait == 0 or early:
                self.depth = self.k
                self.n = 0
                self.probing = True
                self.d1_hits.clear()
            return

        self.n += 1
        w = 1.0 / float(min(self.n, self.cfg.window))
        self.tau += w * (float(m + 1) - self.tau)
        self.cost += w * (cost - self.cost)
        self.first += w * (float(1 if m >= 1 else 0) - self.first)
        self.others += w * (others - self.others)
        win = self.cfg.probe_window if self.probing else self.cfg.window
        if self.n < win:
            return
        if self.others + self.tau < self.cost * (self.others + 1.0 + self.first):
            if self.probing:
                self.period = min(2 * self.period, self.cfg.probe_max)
            self.depth = 1
            self.wait = self.period
            self.d1_hits.clear()
        elif self.probing:
            self.period = self.cfg.probe_first
        self.probing = False

    def step_cycle(self, rows: int, m: int) -> tuple[int, int, int]:
        """Run one lag-coupled cycle (matches adapt.rs Sim::run). Returns (verified_depth, rows, m)."""
        verified = self.block
        self.block = self.depth
        r_eff = min(rows, verified + 1)
        m_eff = min(m, r_eff - 1)
        self.observe(verified, r_eff, m_eff)
        return verified, r_eff, m_eff


def replay_cycles(trace: list[list[Any]], cfg: AdaptConfig) -> dict[str, Any]:
    """Replay one request's trace under the four REPLAY_VARIANTS: "rule" (adapt.rs: the batched cost and the others
    term), "no_others" (the batched cost, others = 0), "fixed_k" (depth K throughout), "fixed_1" (depth 1).

    The token stream is the trace's: each cycle (R, m) is m accepted tokens then one rejected; depth-1 cycles take the
    stream's own acceptance at each position. Each position keeps the call context of the cycle that emitted it (the
    other streams' rows, draft rows and tokens, held fixed: this request's choice only). A cycle alone costs the solo
    table (cycle_ms by R, d1_ms at depth 1); a batched one the call model (it needs only the call's totals, so the
    replay is exact for it). Per variant: own tokens, group tokens (own + the others'), modeled ms,
    cycles and depth-1 cycles. The group rate (group tokens per ms) is what the rule maximises; alone it is the
    request's own.
    """
    cycles = [cycle_fields(c) for c in trace]
    if cycles:
        # the request's depth K: the deepest block it verified
        cfg = replace(cfg, k=max(f["depth"] for f in cycles))
    accepted_bits: list[bool] = []
    pos_ctx: list[tuple[int, int, dict[str, Any]]] = []  # (R, remaining accepted from this pos, call context)
    for i, f in enumerate(cycles):
        own_draft = cycles[i + 1]["depth"] if i + 1 < len(cycles) else f["depth"]
        ctx = {
            "streams": f["streams"],
            "other_rows": f["call_rows"] - f["rows"],
            "other_draft": max(0, f["draft_rows"] - own_draft),
            "others": f["others"],
        }
        r, m = f["rows"], f["m"]
        for j in range(m):
            accepted_bits.append(True)
            pos_ctx.append((r, m - j, ctx))
        accepted_bits.append(False)
        pos_ctx.append((r, 0, ctx))
    total = len(accepted_bits)

    def cycle_ms(ctx: dict[str, Any], dv: int, r: int, dn: int) -> float:
        if ctx["streams"] <= 1:
            return cfg.d1_ms if dv == 1 else cfg.cycle_ms[max(2, min(6, r)) - 2]
        return cfg.call_ms_n(ctx["other_rows"] + r, ctx["other_draft"] + dn)

    out: dict[str, Any] = {}
    for variant in REPLAY_VARIANTS:
        sim = AdaptSim(cfg)
        fixed = {"fixed_k": cfg.k, "fixed_1": 1}.get(variant)
        res = {"tokens": 0, "group_tokens": 0, "ms": 0.0, "cycles": 0, "d1_cycles": 0}
        pos = 0
        while pos < total:
            if fixed is None:
                dv = sim.block
                sim.block = sim.depth
                dn = sim.block
            else:
                dv = dn = fixed
            r_rec, m_rem, ctx = pos_ctx[pos]
            if dv == 1:
                r = 2
                m = 1 if (accepted_bits[pos] and pos + 1 < total) else 0
            else:
                r = min(r_rec, dv + 1)
                m = min(m_rem, r - 1, total - pos - 1)
            if fixed is None:
                if ctx["streams"] <= 1:
                    sim.observe(dv, r, m)
                else:
                    n, od = ctx["other_rows"], ctx["other_draft"]
                    c = cfg.call_ms_n(n + r, od + dn) / cfg.call_ms_n(n + 2, od + 1)
                    o = float(ctx["others"]) if variant == "rule" else 0.0
                    sim.observe_batch(dv, m, c, o)
            res["ms"] += cycle_ms(ctx, dv, r, dn)
            res["tokens"] += m + 1
            res["group_tokens"] += m + 1 + ctx["others"]
            res["cycles"] += 1
            res["d1_cycles"] += 1 if dv == 1 else 0
            pos += m + 1
        out[variant] = res
    return out


def replay_rates(results: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Pool replay_cycles results: per variant group tok/s, own tokens, d1 share and the ratio to the best variant."""
    pooled: dict[str, dict[str, float]] = {}
    for v in REPLAY_VARIANTS:
        g = sum(r[v]["group_tokens"] for r in results)
        ms = sum(r[v]["ms"] for r in results)
        cyc = sum(r[v]["cycles"] for r in results)
        d1 = sum(r[v]["d1_cycles"] for r in results)
        pooled[v] = {
            "tok_s": g * 1000.0 / ms if ms > 0 else 0.0,
            "tokens": float(sum(r[v]["tokens"] for r in results)),
            "d1_share": d1 / cyc if cyc else 0.0,
        }
    best = max(p["tok_s"] for p in pooled.values())
    for p in pooled.values():
        p["ratio"] = p["tok_s"] / best if best > 0 else 1.0
    return pooled


def pool_by_call_rows(cycles: list[list[Any]]) -> dict[int, dict[str, Any]]:
    """Cycle ms pooled by the call's total verify rows N (batched cycles only: streams >= 2): n, p50, mean. Each
    stream of a call contributes its own record (its begin to its finish)."""
    by: dict[int, list[float]] = defaultdict(list)
    for c in cycles:
        f = cycle_fields(c)
        if f["streams"] >= 2 and f["ms"] > 0.0:
            by[f["call_rows"]].append(f["ms"])
    return {
        n: {"n": len(v), "p50": round(statistics.median(v), 3), "mean": round(statistics.fmean(v), 3)}
        for n, v in sorted(by.items())
    }


# ---------------------------------------------------------------------------
# Built-in self-test
# ---------------------------------------------------------------------------


def run_self_test() -> int:
    # 1. AdaptSim matches adapt.rs unit tests
    cfg = AdaptConfig()

    # low_acceptance_drops_after_the_window
    sim = AdaptSim(cfg)
    depths = [sim.step_cycle(2, 0)[0] for _ in range(WINDOW + 4)]
    assert depths == [5] * (WINDOW + 1) + [1, 1, 1], f"unexpected drop depths: {depths}"

    # probe_backoff
    sim = AdaptSim(cfg)
    depths = [sim.step_cycle(2, 0)[0] for _ in range(4000)]
    runs: list[tuple[int, int]] = []
    for d in depths:
        if runs and runs[-1][0] == d:
            runs[-1] = (d, runs[-1][1] + 1)
        else:
            runs.append((d, 1))
    want = [(5, WINDOW + 1)]
    for wait in (32, 64, 128, 256, 512, 512, 512):
        want.extend([(1, wait + 1), (5, PROBE_WINDOW + 1)])
    assert runs[: len(want)] == want, f"probe_backoff mismatch: {runs[:len(want)]} != {want}"

    # 2. Replay on synthetic high-accept (code-like) and low-accept (prose-like) single-stream traces
    def solo(rm: list[tuple[int, int]]) -> list[list[Any]]:
        return [[5, r, m, 0.0] for r, m in rm]

    res_code = replay_rates([replay_cycles(solo([(6, 5)] * 80), cfg)])
    assert res_code["rule"]["d1_share"] == 0.0, res_code
    assert abs(res_code["rule"]["ratio"] - 1.0) < 1e-9, res_code
    assert res_code["rule"]["tok_s"] == res_code["no_others"]["tok_s"] == res_code["fixed_k"]["tok_s"]

    res_prose = replay_rates([replay_cycles(solo([(2, 0)] * 200), cfg)])
    assert res_prose["rule"]["d1_share"] > 0.75, res_prose
    assert res_prose["rule"]["ratio"] > 0.90, res_prose
    assert res_prose["fixed_1"]["d1_share"] == 1.0 and res_prose["fixed_k"]["d1_share"] == 0.0

    # Reasoning -> code transition: early probe recovers faster than blind backoff
    mixed_trace = solo([(2, 0)] * 40 + [(6, 5)] * 120)
    res_base = replay_rates([replay_cycles(mixed_trace, cfg)])
    cfg_early = AdaptConfig(d1_probe_window=14, d1_probe_thresh=13)
    res_early = replay_rates([replay_cycles(mixed_trace, cfg_early)])
    assert res_early["rule"]["tok_s"] >= res_base["rule"]["tok_s"], (res_early, res_base)

    # 2b. The batched call model mirrors adapt.rs (call_costs: same values, same arithmetic order)
    assert verify_ms(10) == VERIFY_MS0 + VERIFY_MS_ROW * 10.0
    assert verify_ms(48) == VERIFY_MS0 * 1.5 + VERIFY_MS_ROW * 48.0
    assert all(verify_ms(n + 1) > verify_ms(n) for n in range(1, 80))
    assert draft_ms(30) == DRAFT_MS0 + DRAFT_MS_ROW * 30.0
    assert call_ms([6] * 6, 30) == verify_ms(36) + draft_ms(30)
    # the same literal as adapt.rs call_costs: the constants agree
    assert abs(call_ms([6, 2, 4], 11) - 39.4143) < 1e-9, repr(call_ms([6, 2, 4], 11))
    inputs = call_inputs([(6, 3, 5), (2, 0, 1), (4, 3, 5)])
    t = call_ms([6, 2, 4], 11)
    assert inputs == [
        (t / call_ms([2, 2, 4], 7), 5.0),
        (t / call_ms([6, 2, 4], 11), 8.0),
        (t / call_ms([6, 2, 2], 7), 5.0),
    ], inputs

    # 2c. coupled_by_the_call: (6, 3) drops beside three full-acceptance streams, keeps beside two depth-1 ones;
    # full_acceptance_keeps
    def group(ks: list[int], rm: list[tuple[int, int]], n: int) -> list[list[int]]:
        sims = [AdaptSim(AdaptConfig(k=k)) for k in ks]
        out = []
        for _ in range(n):
            verified, call = [], []
            for s, (r, m) in zip(sims, rm):
                v = s.block
                s.block = s.depth
                r = min(r, v + 1)
                verified.append(v)
                call.append((r, min(m, r - 1), s.block))
            for s, v, c, (cost, o) in zip(sims, verified, call, call_inputs(call)):
                s.observe_batch(v, c[1], cost, o)
            out.append(verified)
        return out

    d = group([5, 5, 5, 5], [(6, 5), (6, 5), (6, 5), (6, 3)], 200)
    low = [c[3] for c in d]
    low_runs: list[tuple[int, int]] = []
    for x in low:
        if low_runs and low_runs[-1][0] == x:
            low_runs[-1] = (x, low_runs[-1][1] + 1)
        else:
            low_runs.append((x, 1))
    assert low_runs[:2] == [(5, WINDOW + 1), (1, PROBE_FIRST + 1)], low_runs
    assert all(c[:3] == [5, 5, 5] for c in d)
    assert all(c == [1, 1, 5] for c in group([1, 1, 5], [(2, 0), (2, 0), (6, 3)], 200))
    for high in [(6, 5), (5, 4)]:
        for b in range(2, 9):
            for nlow in range(b):
                ks = [5] * (b - nlow) + [1] * nlow
                rm = [high] * (b - nlow) + [(2, 0)] * nlow
                assert all(all(x == 5 for x in c[: b - nlow]) for c in group(ks, rm, 100)), (high, b, nlow)

    # 2d. Batched replay: a (6, 0) request beside two full-acceptance streams (call of 18 rows, others 12 tokens,
    # draft rows 15): the rule drops it, fixed K pays the call model at its recorded rows
    batched = [[5, 6, 0, 40.0, 18, 3, 12, 15]] * 200
    res = replay_cycles(batched, cfg)
    assert res["fixed_k"]["cycles"] == 200 and res["fixed_k"]["group_tokens"] == 200 * 13
    want_ms = 0.0
    for _ in range(200):
        want_ms += call_ms([6, 6, 6], 15)
    assert res["fixed_k"]["ms"] == want_ms, res
    rates = replay_rates([res])
    assert rates["rule"]["d1_share"] > 0.75 and rates["fixed_1"]["d1_share"] == 1.0, rates
    assert rates["rule"]["tok_s"] > rates["fixed_k"]["tok_s"], rates
    pooled = pool_by_call_rows(batched + solo([(6, 5)]))
    assert pooled == {18: {"n": 200, "p50": 40.0, "mean": 40.0}}, pooled
    assert cycle_fields([5, 6, 3, 31.0]) == cycle_fields([5, 6, 3, 31.0, 6, 1, 0, 5])

    # 3. Rank agreement, request matching, and reasoning/answer phase split
    r0 = [
        {
            "event": "dspark_request",
            "rank": 0,
            "tokens": 10,
            "cycles": 3,
            "trace": [[5, 6, 3, 31.0], [5, 4, 1, 30.0], [1, 2, 1, 18.0]],
            "conf": [[-0.1, -0.2, -0.3, -0.4, -0.5], [-0.2, -0.5, -0.8], []],
        }
    ]
    r1 = [
        {
            "event": "dspark_request",
            "rank": 1,
            "tokens": 10,
            "cycles": 3,
            "trace": [[5, 6, 3, 31.2], [5, 4, 1, 29.8], [1, 2, 1, 18.1]],
            "conf": [[-0.1, -0.2, -0.3, -0.4, -0.5], [-0.2, -0.5, -0.8], []],
        }
    ]
    ok, errs = check_rank_agreement(r0, r1)
    assert ok and not errs, errs

    r1_bad = [dict(r1[0], trace=[[5, 6, 2, 31.2], [5, 4, 1, 29.8], [1, 2, 1, 18.1]])]
    ok_bad, errs_bad = check_rank_agreement(r0, r1_bad)
    assert not ok_bad and errs_bad

    speed_ev = [
        {
            "event": "sampled-speed",
            "setting": "thinking",
            "set": "code",
            "id": "humaneval/0",
            "seed": 1000,
            "warmup": False,
            "completion_tokens": 10,
            "reasoning_tokens": 6,
            "tok_s_span": 110.0,
        }
    ]
    matched, merrs = match_requests(r0, speed_ev)
    assert not merrs and len(matched) == 1, merrs
    phases = split_trace_phases(matched[0].trace, 10, 6)
    # Activation = 2 tokens (pos 0..2); cycle 0 emits 4 (pos 2..6 -> reasoning);
    # cycle 1 starts at pos 6 (>= 6 -> answer); cycle 2 starts at pos 8 -> answer.
    assert len(phases["reasoning"]) == 1 and len(phases["answer"]) == 2, phases
    s = summarize_cycles(phases["all"], [110.0])
    assert s["cycles"] == 3 and s["tokens"] == 8 and abs(s["tau"] - 8 / 3) < 1e-3, s

    # 4. Joint width allocation: the best response is the survival threshold; one row's marginal cost
    c = [-0.05, -0.1, -0.2, -0.4, -0.8]
    sv = survivals(c)
    assert all(a >= b for a, b in zip(sv, sv[1:])) and 0.0 < sv[-1] < sv[0] < 1.0, sv
    assert best_width(sv, 0.0, 0, 5) == 4 and best_width(sv, 0.0, 0, 5) == best_width(sv, 0.0, 0, 5)  # not the 0.07 row
    assert best_width([0.01, 0.0], 8.0, 24, 5) == 1  # never below one draft
    assert best_width([0.5, 0.5, 0.5], 0.0, 0, 3) == 3  # equal survivals: every row or none, the fewer on a tie
    assert best_width([0.0, 0.0], 3.0, 10, 5) == 1  # a row that adds no tokens is not bought
    w = [best_width([0.9, 0.8, 0.7, 0.2, 0.1], o, 2 * o, 5 + o) for o in (0, 2, 6, 10)]
    assert w == sorted(w, reverse=True) and w[0] > w[-1], w  # busier calls buy fewer rows
    req = {
        "trace": [[5, 6, 5, 40.0, 24, 4, 12, 20]] * 3 + [[5, 6, 1, 40.0, 24, 4, 12, 20]] * 3 + [[1, 2, 1, 20.0]],
        "conf": [[-0.001] * 5] * 3 + [[-3.0] * 5] * 3 + [[]],
    }
    rep = alloc_replay([req])
    assert set(rep) == {4} and rep[4]["n"] == 6 and rep[4]["keep_tokens"] == 3 * 6 + 3 * 2, rep
    assert rep[4]["alloc_tokens"] <= rep[4]["keep_tokens"] and rep[4]["alloc_ms"] <= rep[4]["keep_ms"], rep

    # every stream of one call narrows: the summed time is the joint call's
    call = [[5, 6, 5, 40.0, 24, 4, 12, 20]] * 4
    rep = alloc_replay([{"trace": call, "conf": [[-3.0] * 5] * 4}])
    cell = rep[4]
    assert cell["narrowed"] == 4 and cell["keep_ms"] == call_ms_n(24, 20), cell
    assert abs(cell["alloc_ms"] - call_ms_n(8, 20)) < 1e-9, cell  # four streams verifying one draft each: 4 x 2 rows

    # 5. A request alone, joined, and alone again: only the cycles of the adaptive depth's own blocks are replayed. The
    # first three were drafted alone (one is that rule's copy, one is verified in the first shared call), the next two in
    # a group by the same rule (one is a copy), and the last alone.
    shared = [[5, 6, 5, 40.0, 12, 2, 6, 10]] * 2 + [[5, 3, 0, 25.0, 3, 1, 0, 4]]
    alone = [[4, 3, 2, 22.0, 3, 1, 0, 4], [4, 5, 4, 26.0, 5, 1, 0, 4], [4, 2, 1, 30.0, 8, 2, 6, 10]]
    group = [[3, 4, 2, 30.0, 8, 2, 4, 6], [3, 4, 3, 30.0, 8, 2, 4, 6]]
    mixed = {
        "rule": "survival",
        "trace": alone + shared + group + [[4, 2, 0, 18.0, 2, 1, 0, 4]],
        "conf": [[-0.1] * 2, [], [-0.1]] + [[-0.1] * 5] * 2 + [[-0.1] * 2, [-0.1] * 3, [], [-0.9]],
        "head": [[1.0] * 2, [], [1.0]] + [[]] * 3 + [[1.0] * 3, [], [0.1]],
    }
    own, n = adaptive_only(mixed)
    assert n == 6 and own["trace"] == shared and len(own["conf"]) == len(own["head"]) == 3, (n, own)
    assert replay_cycles(own["trace"], cfg)["fixed_k"]["tokens"] == 13
    assert alloc_replay([own])[2]["n"] == 2
    old = {"trace": mixed["trace"]}  # a log from before that rule
    assert adaptive_only(old) == (old, 0) and adaptive_only({**mixed, "rule": "adapt"})[1] == 0
    bench = {"config": "leo@d5", "trace": mixed["trace"]}
    assert adaptive_only(bench) == ({**bench, "trace": shared}, 6)
    print("self-test: unit checks PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze per-request DSpark logs and replay Adapt policies.")
    ap.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="NAME:SERVE_DIR:HTTP_JSONL",
        help="Analyze a serve run dir (rank0/log, rank1/log) paired with http_e2e jsonl.",
    )
    ap.add_argument(
        "--bench",
        action="append",
        default=[],
        metavar="NAME:PROMPTS_JSONL",
        help="Analyze a bench prompts.jsonl file.",
    )
    ap.add_argument(
        "--replay",
        nargs="+",
        metavar="TRACE_FILE",
        help="Replay the depth policy variants over prompts.jsonl or rank0/log files.",
    )
    ap.add_argument(
        "--alloc-replay",
        nargs="+",
        metavar="RANK_LOG",
        help="Replay a joint verify-width allocation against the keep rule over rank logs with confidences.",
    )
    ap.add_argument(
        "--alloc-shift",
        type=float,
        default=0.0,
        help="Added to every draft's acceptance estimate in --alloc-replay (sensitivity to the keep fit).",
    )
    ap.add_argument("--d1-ms", type=float, default=D1_CYCLE_MS)
    ap.add_argument(
        "--cycle-ms",
        type=str,
        default=",".join(str(x) for x in CYCLE_MS),
        help="Comma-separated R=2..6 ms (5 floats).",
    )
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--probe-window", type=int, default=PROBE_WINDOW)
    ap.add_argument("--probe-first", type=int, default=PROBE_FIRST)
    ap.add_argument("--probe-max", type=int, default=PROBE_MAX)
    ap.add_argument("--d1-probe-window", type=int, default=0)
    ap.add_argument("--d1-probe-thresh", type=int, default=0)
    ap.add_argument(
        "--verify-ms",
        type=str,
        default=f"{VERIFY_MS0},{VERIFY_MS_ROW}",
        help="Batched verify model: ms per 32 rows (fixed cost), ms per row.",
    )
    ap.add_argument(
        "--draft-ms",
        type=str,
        default=f"{DRAFT_MS0},{DRAFT_MS_ROW}",
        help="Batched draft pass model: fixed ms, ms per draft row.",
    )
    ap.add_argument("--no-strict-rank", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    exit_code = 0

    if args.run:
        run_summaries: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
        for spec in args.run:
            parts = spec.split(":", 2)
            if len(parts) != 3:
                print(f"ERROR: --run expects NAME:SERVE_DIR:HTTP_JSONL, got {spec!r}", file=sys.stderr)
                return 2
            name, serve_dir_s, http_s = parts
            serve_dir, http_path = Path(serve_dir_s), Path(http_s)
            r0 = parse_dspark_requests(serve_dir / "rank0" / "log")
            r1_path = serve_dir / "rank1" / "log"
            if r1_path.is_file():
                r1 = parse_dspark_requests(r1_path)
                ok, errs = check_rank_agreement(r0, r1)
                if ok:
                    print(f"[{name}] rank agreement: PASS ({len(r0)} requests)")
                else:
                    print(f"[{name}] rank agreement: FAIL ({len(errs)} errors)", file=sys.stderr)
                    for e in errs[:10]:
                        print(f"  {e}", file=sys.stderr)
                    if not args.no_strict_rank:
                        exit_code = 1
            speed_ev = parse_sampled_speed(http_path)
            matched, merrs = match_requests(r0, speed_ev)
            if merrs:
                print(f"[{name}] match warnings ({len(merrs)}):", file=sys.stderr)
                for e in merrs[:10]:
                    print(f"  {e}", file=sys.stderr)
            run_summaries[name] = print_run_report(name, matched)

        if len(run_summaries) >= 2:
            names = list(run_summaries.keys())
            base_name = names[0]
            print(f"\n=== Deltas vs {base_name} (pooled ms/tok and tau) ===")
            for other in names[1:]:
                print(f"  {other} - {base_name}:")
                for key in sorted(run_summaries[base_name]):
                    a = run_summaries[base_name][key]
                    b = run_summaries[other].get(key)
                    if not b or not a["pooled_ms_per_tok"] or not b["pooled_ms_per_tok"]:
                        continue
                    d_ms = b["pooled_ms_per_tok"] - a["pooled_ms_per_tok"]
                    pct = -100.0 * d_ms / a["pooled_ms_per_tok"]
                    d_tau = b["tau"] - a["tau"]
                    print(
                        f"    {key[0]:<10} {key[1]:<8} {key[2]:<10} "
                        f"ms/tok {a['pooled_ms_per_tok']:.3f} -> {b['pooled_ms_per_tok']:.3f} "
                        f"({d_ms:+.3f}, {pct:+.2f}%)  tau {a['tau']:.3f} -> {b['tau']:.3f} ({d_tau:+.3f})"
                    )

    if args.bench:
        for spec in args.bench:
            name, path_s = spec.split(":", 1)
            recs = parse_bench_prompts(Path(path_s))
            by_set: dict[str, list[list[Any]]] = defaultdict(list)
            for rec in recs:
                by_set[rec["set"]].extend(rec["trace"])
                by_set["all"].extend(rec["trace"])
            print(f"\n=== Bench: {name} ({len(recs)} records) ===")
            for set_name in sorted(by_set):
                s = summarize_cycles(by_set[set_name])
                print(
                    f"  {set_name:<10} cyc={s['cycles']:<5} tau={s['tau']:.3f} "
                    f"meanR={s['mean_r']:.3f} d1={100*s['d1_share']:.1f}% "
                    f"ms/tok={s['pooled_ms_per_tok']}  {format_r_hist(s['r_hist'], s['cycles'])}"
                )

    if args.replay:
        cycle_ms = [float(x) for x in args.cycle_ms.split(",")]
        if len(cycle_ms) != 5:
            print("ERROR: --cycle-ms requires 5 comma-separated floats (R=2..6)", file=sys.stderr)
            return 2
        verify = tuple(float(x) for x in args.verify_ms.split(","))
        draft = tuple(float(x) for x in args.draft_ms.split(","))
        if len(verify) != 2 or len(draft) != 2:
            print("ERROR: --verify-ms and --draft-ms take 2 floats", file=sys.stderr)
            return 2
        cfg = AdaptConfig(
            d1_ms=args.d1_ms,
            cycle_ms=cycle_ms,
            window=args.window,
            probe_window=args.probe_window,
            probe_first=args.probe_first,
            probe_max=args.probe_max,
            d1_probe_window=args.d1_probe_window,
            d1_probe_thresh=args.d1_probe_thresh,
            verify=(verify[0], verify[1]),
            draft=(draft[0], draft[1]),
        )
        print(
            f"\n=== Replay (d1={cfg.d1_ms}, cycle_ms={cfg.cycle_ms}, verify={cfg.verify}, draft={cfg.draft}, "
            f"W={cfg.window}, PW={cfg.probe_window}, early={cfg.d1_probe_thresh}/{cfg.d1_probe_window}) ==="
        )
        print("  per set and B (the request's most common call size); group tok/s, ratio to the best variant")
        for p_s in args.replay:
            p = Path(p_s)
            if p.name.endswith(".jsonl"):
                found = [(rec["set"], rec) for rec in parse_bench_prompts(p)]
            else:
                found = [("log", req) for req in parse_dspark_requests(p)]
            kept = [(name, *adaptive_only(req)) for name, req in found]
            report_left_out(p.name, sum(n for _, _, n in kept))
            traces = [(name, req.get("trace", [])) for name, req, _ in kept]
            by_key: dict[tuple[str, int], list[list[list[Any]]]] = defaultdict(list)
            all_cycles: list[list[Any]] = []
            for set_name, tr in traces:
                if not tr:
                    continue
                streams = statistics.mode(cycle_fields(c)["streams"] for c in tr)
                by_key[(set_name, streams)].append(tr)
                all_cycles.extend(tr)
            for (set_name, streams), tr_list in sorted(by_key.items()):
                rates = replay_rates([replay_cycles(tr, cfg) for tr in tr_list])
                cells = "  ".join(
                    f"{v}={rates[v]['tok_s']:6.1f} ({rates[v]['ratio']:.4f}, d1 {100 * rates[v]['d1_share']:.0f}%)"
                    for v in REPLAY_VARIANTS
                )
                print(f"  {p.name} [{set_name:<8} B{streams}] n={len(tr_list):<3} {cells}")
            pooled = pool_by_call_rows(all_cycles)
            if pooled:
                cells = "  ".join(f"N{n}: n={v['n']} p50={v['p50']:.2f}" for n, v in pooled.items())
                print(f"  {p.name} batched cycle ms by call rows: {cells}")

    if args.alloc_replay:
        kept = [adaptive_only(r) for p_s in args.alloc_replay for r in parse_dspark_requests(Path(p_s))]
        reqs = [r for r, _ in kept]
        rep = alloc_replay(reqs, args.alloc_shift)
        print(f"\n=== Joint width allocation vs the keep rule (shift {args.alloc_shift:+.2f}; narrowing only) ===")
        report_left_out("rank logs", sum(n for _, n in kept))
        tot: dict[str, float] = defaultdict(float)
        for b, cell in sorted(rep.items()):
            rk, ra = cell["keep_tokens"] / cell["keep_ms"], cell["alloc_tokens"] / cell["alloc_ms"]
            print(
                f"  B={b} n={int(cell['n'])} keep {rk * 1000:.1f} tok/s alloc {ra * 1000:.1f} tok/s "
                f"({ra / rk - 1:+.2%}) narrowed {cell['narrowed'] / cell['n']:.1%}"
            )
            for key, v in cell.items():
                tot[key] += v
        if tot:
            rk, ra = tot["keep_tokens"] / tot["keep_ms"], tot["alloc_tokens"] / tot["alloc_ms"]
            print(f"  all keep {rk * 1000:.1f} tok/s alloc {ra * 1000:.1f} tok/s ({ra / rk - 1:+.2%})")

    if not (args.run or args.bench or args.replay or args.alloc_replay or args.self_test):
        ap.print_help()
        return 2

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
