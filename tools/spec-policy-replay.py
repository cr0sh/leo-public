#!/usr/bin/env python3
"""Chooses the one-stream speculation rule: replays depth and width policies over texts recorded by `probe spec-policy`.

  PY="uv run --no-project --python 3.12 --with numpy==2.5.5 --with scipy==1.18.1 --with numba==0.68.1 python"
  $PY tools/spec-policy-replay.py controls RUN...                                  # is the recording sound? what does a cycle cost?
  $PY tools/spec-policy-replay.py price HEAD_RUN --train RUN --out price.json      # what the confidence head costs a cycle
  $PY tools/spec-policy-replay.py train RUN... [--price price.json] [--served LOG] --out frozen.json
  $PY tools/spec-policy-replay.py score --train RUN... --sealed RUN... --frozen frozen.json
  $PY tools/spec-policy-replay.py --self-test

RUN is a run directory of `leoctl run -- probe spec-policy` (docs/ops.md), HEAD_RUN one with `--no-anchors`. `train` picks and fits
on the training prompts and freezes the result; `score` applies it once to prompts that no choice has seen. A failed control ends a
command before it prints a policy's number. `--served LOG` compares the replayed `Adapt` rule with rank 0's log of a served launch of
tools/decode-profile.py's workload. `--threads N` (default 1).

How a policy is replayed. Given the text, draft j of a block is accepted with probability u = min(1, q(t) / p(t)), t the text's token,
and a rejected one is a draw from (q - p)+, which the recorder drew once per row, with the draft's rows behind it. So a cycle at a
position needs one uniform number per row; every policy sees the same ones. A policy decides the width from the confidences of the rows
its block shows, and the next depth before it knows how many drafts were accepted, as serving does. Clamps, context copies and `Adapt`
follow crates/leo-model/src/dspark (mod.rs, copy.rs, adapt.rs).

What a cycle costs is fitted on the recording's own live cycles: the prompt's level + (depth, verified rows, draft read or not) + next
depth + a miss, by Huber's weights. The recorder draws depth, width and read at random, so these add up.

The arms: N verifies all of a fixed depth; S a fixed depth and one threshold on the survival estimate; B a fixed depth and one threshold
per row, from the costs by backward induction; R is `Adapt` with the new costs; C chooses the next depth from a table. The estimate of a
row's acceptance is the served fit (`KEEP_FIT`), its form refitted, a fit on the top log-probability ("lp"), the sigmoid of the
checkpoint's confidence head ("head"), or a fit on both. On the training prompts each prompt's estimates come from the other prompts.

The choice: the fastest within the gap limits; of those within 1 % in tokens/s the one with the smallest p95; of equal ones the simplest.
The verdict on the sealed prompts: "stop" below 1.5 %; "adopt" if the 95 % interval excludes 0, the gap limits hold and every launch's
own costs give a gain; else "inconclusive".
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numba
import numpy as np
from numba import njit, prange
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr
from scipy.stats import t as student

KINDS = ("code", "prose", "4.6k", "16.6k")
SHARE = np.array([4, 4, 2, 2]) / 12  # of the benchmark's 12 prompts
MIN_GAIN = 0.015
P95_MAX, P99_MORE = 30.0, 2.0  # ms: the limit of p95; of p99 above the Adapt rule's
P95_LOW = 25.5  # ms: the second choice's limit of p95; its p99 may not exceed the Adapt rule's
TIE = 0.01
TRAIN_REPS, SCORE_REPS = 64, 200

# crates/leo-model/src/dspark: draft.rs, adapt.rs (sampled), and the draft rings' window
KEEP_FIT, KEEP_TAU = (-0.2948, 0.9149, -0.6451), 0.45
D1_MS, CYCLE_MS = 17.67, np.array([19.88, 24.85, 27.53, 30.05, 32.53])  # verify rows R = 2 .. 6
RINGS = 128

# Of the served benchmark (three launches, 2026-12-23), ms. While the rings fill a cycle costs more (+0.44 +- 0.04, 172 cycles without a
# kernel compile); the recorder's own cycles of that kind compile kernels and are left out of the fit. A context copy against a drafted
# block of its size: right after a draft, whose dropped block still runs, and after another copy (26 copies per launch).
FILL_MS, COPY_FIRST_MS, COPY_AGAIN_MS = 0.44, -1.25, -3.9
LAUNCH_SD, LEVEL_SD = 0.2, 0.4  # ms, between launches: per cost, and in the level; used while only one launch is recorded
MIN_CELL = 50  # a (depth, rows) with fewer residuals borrows those of the same rows
BIN_MS, BINS = 0.02, 7500  # the gap histogram
BANDS = np.array([0.5, 0.95])  # of row 1's top probability and of the anchor's own, the states of arm C's table
TABLE_DEPTHS = (1, 3, 5)

FIXED, ADAPT, TABLE, EXPLORE = 0, 1, 2, 3  # how the next depth is chosen
RULE, FULL = 0, 1  # how the width is chosen


# --- the serving rules and the replay -----------------------------------------------------------------------------------
# Row j of a block is stored at j - 1. Depths index the first axis (0 unused). The block at position s of a text predicts ids[s + j].


def keep_estimate(lp):
    """The served keep rule's chance that a draft with this top log-probability is accepted (draft.rs)."""
    lp = np.minimum(np.asarray(lp, float), -1e-6)
    return 1 / (1 + np.exp(-(KEEP_FIT[0] + KEEP_FIT[1] * lp + KEEP_FIT[2] * np.log1p(-np.exp(lp)))))


@njit(cache=True)
def adapt_start(avg, st, k):
    """avg: tokens, cost, first; st: depth, cycles, probing, period, wait, outcomes at depth 1 (bits), their number."""
    avg[:] = 0.0
    st[:] = 0
    st[0], st[3] = k, 32


@njit(cache=True)
def adapt_observe(avg, st, k, rel, block, rows, m):
    """`Adapt::observe` of a sampled request alone; rel[R - 2]: the cycle's cost over a depth-1 cycle's."""
    if block != st[0]:
        return
    if st[0] == 1:
        st[4] -= 1
        st[5] = ((st[5] << 1) | (m >= 1)) & ((1 << 14) - 1)
        st[6] = min(st[6] + 1, 14)
        ones = 0
        for i in range(14):
            ones += (st[5] >> i) & 1
        if st[4] == 0 or (st[6] == 14 and ones >= 13):
            st[0], st[1], st[2], st[5], st[6] = k, 0, 1, 0, 0
        return
    st[1] += 1
    w = 1.0 / min(st[1], 16)
    avg[0] += w * ((m + 1) - avg[0])
    avg[1] += w * (rel[min(max(rows, 2), 6) - 2] - avg[1])
    avg[2] += w * ((1.0 if m >= 1 else 0.0) - avg[2])
    if st[1] < (8 if st[2] else 16):
        return
    if avg[0] < avg[1] * (1.0 + avg[2]):
        if st[2]:
            st[3] = min(2 * st[3], 512)
        st[0], st[4], st[5], st[6] = 1, st[3], 0, 0
    elif st[2]:
        st[3] = 32
    st[2] = 0


@njit(cache=True)
def copy_table(ids, prompt, avail, match):
    """`ContextCopy::propose` at every emitted position e: how many tokens a copy could hold (0: no match of 12; at most 7), and how
    many of them equal the text that follows. ids: prompt and text."""
    n = len(ids)
    prev = np.full(n, -1, np.int64)  # the previous end of the same three tokens
    last = {np.int64(-1): np.int64(-1)}
    for end in range(2, n):
        key = (np.int64(ids[end - 2]) << 40) | (np.int64(ids[end - 1]) << 20) | np.int64(ids[end])
        prev[end] = last.get(key, np.int64(-1))
        last[key] = np.int64(end)
    for e in range(n - prompt):
        tail = prompt + e
        avail[e] = match[e] = 0
        if tail < 12:
            continue
        best, longest, seen, end = 0, 0, 0, tail
        while end >= 0 and seen < 32:
            if end < tail:
                length, most = 3, min(64, end + 1)
                while length < most and ids[end - length] == ids[tail - length]:
                    length += 1
                if length > longest:
                    best, longest = end, length
                    if length == 64:
                        break
            seen += 1
            end = prev[end]
        if longest < 12:
            continue
        avail[e] = min(7, tail - best)
        k = 0
        while k < avail[e] and tail + 1 + k < n and ids[best + 1 + k] == ids[tail + 1 + k]:
            k += 1
        match[e] = k


@njit(cache=True, inline="always")
def uniform(seed, rep, position, row):
    """A number in [0, 1), the same for every policy and depth."""
    z = (np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)) ^ (np.uint64(rep + 1) * np.uint64(0xC2B2AE3D27D4EB4F))
    z ^= np.uint64(position + 1) * np.uint64(0x165667B19E3779F9) ^ np.uint64(row + 1) * np.uint64(0xD6E8FEB86659FD93)
    for _ in range(2):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z ^= z >> np.uint64(31)
    return float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def decide(width, d, p, tau):
    """The drafts to verify of a block of depth d: all, or row j while p[1] .. p[j] >= tau[j]. The first row always. A leading run: the
    decision on a row reads nothing behind it."""
    if width == FULL:
        return d
    survival = p[0]
    for j in range(1, d):
        survival *= p[j]
        if not survival >= tau[j]:
            return j
    return d


@njit(cache=True, parallel=True)
def simulate(start, size, cap, prompt, u, on, off, avail, match, band, band_raw, vals, width, ctl, d0, tau, tab, tab1, rel, reps, seed):
    """Means over `reps` replays, per prompt: drafts [d - 1, K - 1, read, next - 1, miss + 2 filling], the cycles that verified K drafts
    of a block of depth d; copies [after a copy, length - 1, next - 1, filling]; sums [tokens, cycles, accepted drafts]. With EXPLORE
    (random next depths) also the summed values `vals` of the next block and the visits, by state [d, K - 1, band]."""
    prompts = len(size)
    drafts, copies, sums = np.zeros((prompts, 5, 5, 2, 5, 4)), np.zeros((prompts, 2, 5, 5, 2)), np.zeros((prompts, 3))
    value, visits = np.zeros((prompts, 6, 5, 3, 6)), np.zeros((prompts, 6, 5, 3))
    for i in prange(prompts):
        avg, st, p = np.zeros(3), np.zeros(7, np.int64), np.zeros(5)
        for r in range(reps):
            s, d, copy, quiet, misses = 1, d0, 0, 0, 0
            adapt_start(avg, st, d0)
            while s < size[i] - 1:
                g, left, read = start[i] + s, size[i] - 1 - s, 1
                if copy:
                    k = d
                    good = min(match[g], d)
                else:
                    good = 0  # the drafts accepted if all were verified
                    while good < d and uniform(seed, r, g, good) < u[d, g, good]:
                        good += 1
                    if width == RULE:
                        for j in range(d):
                            p[j] = on[d, g, j] if j <= good else off[d, g, good, j]
                    k = decide(width, d, p, tau[d])
                    good = min(good, k)
                    if width == FULL and d > 1:
                        read = 0
                miss = 1 if good < k else 0
                m = min(good, left - 1)
                e = s + m + 1
                state = 2 if copy else band[d, g]
                following = d0
                if ctl == ADAPT:
                    following = st[0]
                elif ctl == TABLE:
                    following = tab1[band_raw[g]] if d == 1 else tab[d, k - 1, state]
                elif ctl == EXPLORE:
                    following = TABLE_DEPTHS[int(uniform(seed + 7, r, g, 0) * len(TABLE_DEPTHS))]
                filling = 1 if prompt[i] + s < RINGS else 0
                if copy:
                    copies[i, copy - 1, d - 1, following - 1, filling] += 1
                else:
                    drafts[i, d - 1, k - 1, read, following - 1, miss + 2 * filling] += 1
                sums[i, 0] += m + 1
                sums[i, 1] += 1
                sums[i, 2] += m
                if ctl == EXPLORE and e < size[i] - 6:
                    a, b = (0, band_raw[g]) if d == 1 else (k - 1, state)
                    visits[i, d, a, b] += 1
                    for c in TABLE_DEPTHS:
                        value[i, d, a, b, c] += vals[c, start[i] + e]
                if copy:  # `ContextCopy::observe`: four copies without a hit pause it for eight cycles
                    misses = 0 if m > 0 else misses + 1
                    if misses >= 4:
                        misses, quiet = 0, 8
                if ctl == ADAPT:
                    adapt_observe(avg, st, d0, rel, d, k + 1, m)
                again = 2 if copy else 1
                copy = 0
                if quiet > 0:
                    quiet -= 1
                elif following >= 2 and e < size[i] and cap[i] - e - 2 >= following and avail[start[i] + e] >= following:
                    copy = again
                s, d = e, following
    return drafts / reps, copies / reps, sums / reps, value, visits


@njit(cache=True, parallel=True)
def block_values(u, on, off, tau, cell, v):
    """[depth, position]: what a block is expected to bring at v ms per token less its cost cell[d, K - 1]; NaN where a row is missing."""
    depths, n = u.shape[0], u.shape[1]
    out = np.full((depths, n), np.nan)
    for g in prange(n):
        p = np.zeros(5)
        for d in range(1, depths):
            if np.isnan(u[d, g, 0]):
                continue
            total, reach = 0.0, 1.0
            for i in range(d + 1):  # i drafts accepted if all were verified
                chance = reach if i == d else reach * (1 - u[d, g, i])
                if i < d:
                    reach *= u[d, g, i]
                if chance == 0.0:
                    continue
                for j in range(d):
                    p[j] = on[d, g, j] if j <= i else off[d, g, i, j]
                k = decide(RULE, d, p, tau[d])
                total += chance * (v * (min(i, k) + 1) - cell[d, k - 1])
            out[d, g] = total
    return out


# --- the recording ------------------------------------------------------------------------------------------------------


def kind_of(case, group):
    """code, prose, 4.6k or 16.6k. Of tools/decode-profile.py's short cases the first four are code."""
    if group != "short":
        return group
    name, _, number = case.rpartition("-")
    return {"code": "code", "prose": "prose"}.get(name.split("-")[-1]) or ("code" if int(number) < 4 else "prose")


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def read_run(run, anchors=True):
    """The requests of a run directory (rank 0's files) with their live cycles and, with `anchors`, the arrays at every position."""
    folder, cycles, out = Path(run) / "rank0", {}, []
    for c in jsonl(folder / "cycles.jsonl"):
        cycles.setdefault(c["prompt"], []).append(c)
    for p in jsonl(folder / "prompts.jsonl"):
        arrays = {}
        head = json.loads((folder / f"anchors-{p['id']}.json").read_text()) if anchors else dict(arrays=[], depths=[])
        blob = (folder / f"anchors-{p['id']}.bin").read_bytes() if anchors else b""
        for a in head["arrays"]:
            dtype = {"f32": np.float32, "i32": np.int32}[a["dtype"]]
            arrays[a["name"]] = np.frombuffer(blob, dtype, int(np.prod(a["shape"])), a["offset"]).reshape(a["shape"])
        out.append(dict(id=p["id"], kind=kind_of(p["id"], p["set"]), launch=str(run), cap=p["cap"], depths=head["depths"], arrays=arrays,
                        prompt=np.array(p["prompt_ids"], np.int64), ids=np.array(p["ids"], np.int64),
                        cycles=sorted(cycles.get(p["id"], []), key=lambda c: c["cycle"])))
    return out


def rank_differences(run):
    """What differs between the ranks (all but the times), or between rank 0's arrays and their digests."""
    a, b, bad = Path(run) / "rank0", Path(run) / "rank1", []
    if (a / "prompts.jsonl").read_bytes() != (b / "prompts.jsonl").read_bytes():
        bad.append("prompts.jsonl")
    untimed = lambda path: [{k: v for k, v in c.items() if not k.startswith("ms")} for c in jsonl(path)]
    if untimed(a / "cycles.jsonl") != untimed(b / "cycles.jsonl"):
        bad.append("cycles.jsonl")
    for f in sorted(a.glob("anchors-*.json")):
        head, blob = json.loads(f.read_text()), f.with_suffix(".bin").read_bytes()
        if head != json.loads((b / f.name).read_text()):
            bad.append(f.name)
        for x in head["arrays"]:
            part = blob[x["offset"] : x["offset"] + 4 * int(np.prod(x["shape"]))]
            if hashlib.sha256(part).hexdigest() != x["sha256"]:
                bad.append(f"{f.name}: {x['name']}")
    return bad


def read_runs(runs, anchors=True):
    """The requests of all runs; refuses a run or a prompt that is given twice."""
    recs = [r for run in runs for r in read_run(run, anchors)]
    seen = {}
    for r in recs:
        first = seen.setdefault(tuple(r["prompt"].tolist()), r)
        if first is not r:
            raise SystemExit(f"the same prompt twice: {first['launch']} {first['id']} and {r['launch']} {r['id']}")
    return recs


class Data:
    """The arrays of all texts, one after the other: [depth, position, row], behind a miss [depth, position, missed row, row]."""

    def __init__(self, recs):
        self.recs = recs
        self.size = np.array([len(r["ids"]) for r in recs])
        self.start = np.r_[0, self.size.cumsum()[:-1]]
        self.n = n = int(self.size.sum())
        self.cap = np.array([r["cap"] for r in recs])
        self.prompt = np.array([len(r["prompt"]) for r in recs])
        self.kind = np.array([KINDS.index(r["kind"]) for r in recs])
        self.prompt_of = np.repeat(np.arange(len(recs)), self.size)
        self.depths = sorted(set.intersection(*[set(r["depths"]) for r in recs]))
        rows, behind = np.full((6, n, 5), np.nan), np.full((6, n, 5, 5), np.nan)
        self.lp, self.q, self.p, self.A = (rows.copy() for _ in range(4))
        self.off_lp, self.off_q, self.off_p, raw = behind.copy(), behind.copy(), rows.copy(), np.full(n, np.nan)
        self.has_head = all(f"d{d}.head" in r["arrays"] for r in recs for d in self.depths)
        self.head, self.off_head = rows.copy(), behind.copy()
        self.avail, self.match = np.zeros(n, np.int64), np.zeros(n, np.int64)
        for r, a, z in zip(recs, self.start, self.start + self.size):
            x = r["arrays"]
            raw[a:z] = x["raw_lp"]
            for d in self.depths:
                for name, to in (("lp", self.lp), ("q_t", self.q), ("p_t", self.p), ("A", self.A), ("off.p_x", self.off_p)):
                    to[d, a:z, :d] = x[f"d{d}.{name}"]
                for name, to in (("off.lp", self.off_lp), ("off.q_x", self.off_q)):
                    to[d, a:z, :d, :d] = x[f"d{d}.{name}"]
                if self.has_head:
                    self.head[d, a:z, :d] = x[f"d{d}.head"]
                    if f"d{d}.off.head" in x:
                        self.off_head[d, a:z, :d, :d] = x[f"d{d}.off.head"]
            copy_table(np.concatenate([r["prompt"], r["ids"]]), len(r["prompt"]), self.avail[a:z], self.match[a:z])
        if (zero := int((self.p == 0).sum())):
            raise SystemExit(f"p = 0 for {zero} tokens of the text: the recorded p is not the one the text was drawn from")
        with np.errstate(invalid="ignore"):
            self.u = np.minimum(1.0, self.q / self.p)
        # a row's weight on the text: the chance that the rows before it were accepted; 0 where there is no row
        self.weight = np.concatenate([np.ones((6, n, 1)), np.cumprod(self.u, 2)[:, :, :4]], 2)
        self.weight[~np.isfinite(self.u)] = 0
        top = np.exp(self.lp[:, :, 0])
        self.band = np.where(np.isfinite(top), np.digitize(np.nan_to_num(top), BANDS), 0)
        self.band_raw = np.digitize(np.exp(np.nan_to_num(raw, nan=-9)), BANDS)

    def token_weights(self):
        """Per prompt, so that every kind has its share of the benchmark's tokens."""
        out, tokens = np.zeros(len(self.recs)), self.size - 2
        for k in range(4):
            if (m := self.kind == k).any():
                out[m] = SHARE[k] / tokens[m].sum()
        return out / sum(SHARE[k] for k in range(4) if (self.kind == k).any())


# --- what a cycle costs -------------------------------------------------------------------------------------------------


class Costs:
    """ms of a live cycle = its prompt's level + beta . x, x one-hot in the cell (d, K, read) over (1, 1) and in the next depth over 1,
    plus a miss and the filling rings. A prompt's times use its own level, so levels are never compared between launches. `priced`: the
    launches whose cycles set the prices (default: all); the others only show how much launches differ."""

    NEXT, MISS, FILL, SIZE = 50, 55, 56, 57

    @staticmethod
    def cell(d, k, read):
        return (np.asarray(d) - 1) * 10 + (np.asarray(k) - 1) * 2 + np.where(np.asarray(d) == 1, 1, read)

    @classmethod
    def row(cls, c):
        x = np.zeros(cls.SIZE)
        x[cls.cell(c["d"], c["k"], int(c["read"]))] = 1
        x[cls.NEXT + c["next"] - 1] = 1
        x[cls.MISS] = c["m"] < c["k"]
        return x

    def __init__(self, recs, priced=None):
        if any(c.get("head") for r in recs for c in r["cycles"]):
            raise SystemExit("live cycles computed the confidence head, whose cost would hide in the ordinary prices: such a run is for `price`")
        rows = [(self.row(c), c["ms_period"], i) for i, r in enumerate(recs) for c in timed_cycles(r)]
        if not rows:
            raise SystemExit("no timed cycle with full rings")
        self.x, self.y, self.who = (np.array(v) for v in zip(*rows))
        self.launch = np.array([r["launch"] for r in recs])
        self.prompts = len(recs)
        if missing := [r["id"] for i, r in enumerate(recs) if not (self.who == i).any()]:
            raise SystemExit(f"no timed cycle in {missing}: these prompts have no level")
        seen = self.x.sum(0) > 0
        seen[[self.cell(1, 1, 1), self.NEXT]] = False  # what every price is measured against
        self.use = np.where(seen)[0]
        self.priced = np.isin(self.launch, sorted(priced or set(self.launch)))
        self.beta, self.normal, self.moment = self.fit(self.priced)
        self.mean_x = np.array([self.x[self.who == i].mean(0) for i in range(self.prompts)])
        self.mean_y = np.array([self.y[self.who == i].mean() for i in range(self.prompts)])
        rest = self.y - np.einsum("ij,j->i", self.x, self.beta) - (self.mean_y - self.mean_x @ self.beta)[self.who]
        on = self.on = self.priced[self.who]
        cell, rest = self.x[on, :50].argmax(1), rest[on]
        self.count = np.bincount(cell, minlength=50)
        # Huber's weights set stalls aside; `plain` has every cell's mean residual added, so its stalls are priced in
        self.stall = np.bincount(cell, rest, 50) / np.maximum(self.count, 1)
        self.stall_se = np.array([rest[cell == c].std() / math.sqrt(max(1, self.count[c])) if self.count[c] else 0.0 for c in range(50)])
        self.plain = self.beta.copy()
        self.plain[:50] += self.stall
        self.residuals = {}
        for c in range(50):
            own, same = rest[cell == c], rest[(cell % 10) // 2 == (c % 10) // 2]
            self.residuals[c] = own if len(own) >= MIN_CELL else same if len(same) >= MIN_CELL else rest

    def moments(self, w):
        """Per prompt the weighted normal equations of its centred rows."""
        a, b = np.zeros((self.prompts, len(self.use), len(self.use))), np.zeros((self.prompts, len(self.use)))
        for i in range(self.prompts):
            m = self.who == i
            if (v := w[m]).sum() == 0:
                continue
            x, y = self.x[m][:, self.use], self.y[m]
            x, y = x - np.average(x, axis=0, weights=v), y - np.average(y, weights=v)
            a[i], b[i] = (x * v[:, None]).T @ x, (x * v[:, None]).T @ y
        return a, b

    def solve(self, a, b):
        out = np.zeros(self.SIZE)
        out[self.FILL] = FILL_MS
        out[self.use] = np.linalg.solve(a.sum(0) + 1e-6 * np.eye(len(self.use)), b.sum(0))
        return out

    def rest(self, beta):
        """The residuals, each prompt's median taken off."""
        r = self.y - self.x @ beta
        return r - np.array([np.median(r[self.who == i]) for i in range(self.prompts)])[self.who]

    def fit(self, prompts):
        """Huber's fit on these prompts alone: beta and its normal equations. Refuses if they never timed what others did."""
        on = prompts[self.who]
        need = self.x[~on].sum(0)
        need[[self.cell(1, 1, 1), self.NEXT]] += 1
        self.refuse(need, self.x[on].sum(0) > 0, ", ".join(Path(v).name for v in sorted(set(self.launch[prompts]))))
        w = on * 1.0
        for _ in range(12):
            r = self.rest(self.solve(*self.moments(w)))
            limit = 1.345 * 1.4826 * np.median(np.abs(r[on] - np.median(r[on])))
            w = on * np.minimum(1, limit / np.maximum(np.abs(r), 1e-9))
        a, b = self.moments(w)
        return self.solve(a, b), a, b

    def refuse(self, need, seen=None, where=""):
        """Stops if something that is needed was never timed: its price would silently be a depth-1 cycle's."""
        seen = self.x[self.on].sum(0) > 0 if seen is None else seen
        bad = [int(i) for i in np.where((np.abs(need) > 0) & ~seen)[0] if i != self.FILL]
        name = lambda i: "a miss" if i == 55 else f"next depth {i - 49}" if i >= 50 else cell_name(i)
        if bad:
            raise SystemExit(f"never timed{f' in {where}' if where else ''}: {', '.join(map(name, bad))}; nothing can be priced")

    def levels(self, prompts, betas):
        """[draws, prompts]: what a cycle of each prompt costs before its features."""
        return self.mean_y[prompts] - np.atleast_2d(betas) @ self.mean_x[prompts].T

    def worlds(self, prompts, draws, rng):
        """(betas, levels, divisor, degrees of freedom): these prompts as if they had run in every launch, with its own costs and level.
        The variance of a gain over them, divided, is what the launches add to its error. With one launch: resamples of its prompts plus
        LAUNCH_SD and LEVEL_SD."""
        names = sorted(set(self.launch))
        if len(names) > 1:
            betas = np.array([self.fit(self.launch == name)[0] for name in names])
            at = np.array([names.index(v) for v in self.launch])
            levels = np.array([self.levels(np.arange(self.prompts), b)[0] for b in betas])
            mean = np.array([levels[k][at == k].mean() for k in range(len(names))])
            own = levels[at[prompts], prompts] - mean[at[prompts]]
            return betas, mean[:, None] + own[None, :], len(set(at[prompts])), len(names) - 1
        times = np.zeros((draws, self.prompts))
        np.add.at(times, (np.arange(draws)[:, None], rng.integers(0, self.prompts, (draws, max(1, self.prompts - 1)))), 1)
        a = np.einsum("bp,pij->bij", times, self.normal) + 1e-3 * np.eye(len(self.use))
        b = np.einsum("bp,pi->bi", times, self.moment) + 1e-3 * self.beta[self.use]
        out = np.zeros((draws, self.SIZE))
        out[:, self.FILL] = FILL_MS
        out[:, self.use] = np.linalg.solve(a, b[:, :, None])[:, :, 0]
        levels = self.levels(prompts, out) + LEVEL_SD * rng.normal(size=(draws, 1))
        cells = self.use[self.use < 50]
        out[:, cells] += LAUNCH_SD * rng.normal(size=(draws, len(cells)))
        return out, levels, 1, max(1, self.prompts - 1)

    def table(self):
        """[d, K - 1]: what a policy plans with, ms over (1, 1) of a cycle that read its draft, one draft of the same depth included."""
        out = np.zeros((6, 5))
        for d in range(1, 6):
            for k in range(1, 6):
                out[d, k - 1] = self.beta[self.cell(d, min(k, d), 1)] + self.beta[self.NEXT + d - 1]
        return out

    def report(self, rng):
        betas, *_ = self.worlds(np.arange(self.prompts), 400, rng)
        launches = len(set(self.launch[self.priced]))
        sd = betas.std(0, ddof=1) / math.sqrt(launches)
        noise = np.median(np.abs(self.rest(self.beta)[self.on])) * 1.4826
        seen = set(self.use.tolist()) | {int(self.cell(1, 1, 1))}
        out = [f"Costs over a depth-1 cycle, ms +- standard error, one draft of the same depth included ({int(self.on.sum())} cycles of "
               f"{launches} launch(es), noise {noise:.2f} ms):",
               "| Depth | " + " | ".join(f"R {k}" for k in range(2, 7)) + " | R 2, draft not read |", "|---:|" + "---:|" * 6]
        for d in range(1, 6):
            draft, line = self.beta[self.NEXT + d - 1], [str(d)]
            for k in range(1, 6):
                c = int(self.cell(d, k, 1))
                line.append(f"{self.beta[c] + draft:+.2f} +- {sd[c]:.2f}" if k <= d and c in seen else "")
            c = int(self.cell(d, 1, 0))
            line.append(f"{self.beta[c] + draft:+.2f}" if d > 1 and c in seen else "")
            out.append("| " + " | ".join(line) + " |")
        following = " ".join(f"{b:+.2f}" for b in self.beta[self.NEXT + 1 : self.NEXT + 5])
        out.append(f"Next depth 2 .. 5 over 1: {following}; a miss {self.beta[self.MISS]:+.2f}; filling rings {FILL_MS:+.2f} (fixed).")
        return "\n".join(out)


def timed_cycles(rec):
    """The cycles that can be priced: not the first (it follows the activation), full rings."""
    return [c for c in rec["cycles"][1:] if c["ms_period"] is not None and c["prepared"]]


def cell_name(c):
    return f"depth {c // 10 + 1}, R {(c % 10) // 2 + 2}{'' if c % 2 else ', draft not read'}"


class Outcome:
    """What a policy did per prompt, as the features of the costs. head: (ms, standard error, ms with stalls) of the confidence head,
    paid by every cycle at depth > 1 and by a first copy (its dropped block was drafted)."""

    def __init__(self, drafts, copies, sums, head=(0.0, 0.0, 0.0)):
        self.drafts, self.copies, self.sums, self.head = drafts, copies, sums, head
        self.with_head = drafts[:, 1:].sum((1, 2, 3, 4, 5)) + copies[:, 0].sum((1, 2, 3))
        x = self.x = np.zeros((len(sums), Costs.SIZE))
        self.fixed = np.zeros(len(sums))
        for d in range(1, 6):
            for k in range(1, d + 1):
                for read in (0, 1):
                    x[:, Costs.cell(d, k, read)] += drafts[:, d - 1, k - 1, read].sum((1, 2))
        x[:, Costs.NEXT : Costs.NEXT + 5] = drafts.sum((1, 2, 3, 5)) + copies.sum((1, 2, 4))
        x[:, Costs.MISS] = drafts[..., 1::2].sum((1, 2, 3, 4, 5))
        x[:, Costs.FILL] = drafts[..., 2:].sum((1, 2, 3, 4, 5)) + copies[..., 1].sum((1, 2, 3))
        for d in range(2, 6):
            first, again = copies[:, 0, d - 1].sum((1, 2)), copies[:, 1, d - 1].sum((1, 2))
            x[:, Costs.cell(d, d, 1)] += first + again
            x[:, Costs.cell(5, 1, 1)] += again  # no draft at all: the served price was taken at depth 5
            x[:, Costs.cell(d, 1, 1)] -= again
            self.fixed += COPY_FIRST_MS * first + COPY_AGAIN_MS * again
        self.fixed += head[0] * self.with_head

    def ms(self, costs, prompts, betas, levels=None, head_more=0.0):
        """[draws, prompts]; prompts: their places in `costs`."""
        costs.refuse(self.x.any(0) * 1.0)
        levels = costs.levels(prompts, betas) if levels is None else levels
        return self.sums[:, 1] * levels + self.fixed + head_more * self.with_head + np.atleast_2d(betas) @ self.x.T

    def gaps(self, costs, prompts, weights):
        """p95 and p99 of the gaps between streamed tokens: a cycle's tokens come at once, after its price plus a measured residual of its
        cell, stalls included."""
        costs.refuse(self.x.any(0) * 1.0)
        level = costs.levels(prompts, costs.beta)[0]
        beta, near = costs.beta, np.zeros((50, BINS))
        put = lambda c, ms, w: np.add.at(near, (c, int(np.clip(ms / BIN_MS, 0, BINS - 1))), w)
        for i, d, k, read, n, state in zip(*np.nonzero(self.drafts)):
            c = int(Costs.cell(d + 1, k + 1, read))
            ms = level[i] + beta[c] + beta[Costs.NEXT + n] + beta[Costs.MISS] * (state & 1) + beta[Costs.FILL] * (state >> 1)
            put(c, ms + (self.head[0] if d else 0), weights[i] * self.drafts[i, d, k, read, n, state])
        for i, again, d, n, filling in zip(*np.nonzero(self.copies)):
            c = int(Costs.cell(d + 1, d + 1, 1))
            ms = level[i] + beta[c] + beta[Costs.NEXT + n] + beta[Costs.FILL] * filling
            if again:
                ms += COPY_AGAIN_MS + beta[Costs.cell(5, 1, 1)] - beta[Costs.cell(d + 1, 1, 1)]
            else:
                ms += self.head[0] + COPY_FIRST_MS
            put(c, ms, weights[i] * self.copies[i, again, d, n, filling])
        total, half, size = np.zeros(2 * BINS), BINS // 2, 4 * BINS
        for c in np.where(near.sum(1) > 0)[0]:
            noise = costs.residuals[c]
            spread = np.bincount(np.clip(np.round(noise / BIN_MS).astype(int) + half, 0, BINS - 1), minlength=BINS) / len(noise)
            total += np.fft.irfft(np.fft.rfft(near[c], size) * np.fft.rfft(spread, size), size)[half : half + 2 * BINS]
        total = np.maximum(total, 0)
        below = (weights * self.sums[:, 2]).sum() + np.cumsum(total)
        out = []
        for want in (0.95 * below[-1], 0.99 * below[-1]):
            i = int(np.searchsorted(below, want))
            out.append(float((i + 1 - (below[i] - want) / max(total[i], 1e-300)) * BIN_MS))  # inside the bin
        return out

    def shares(self, weights):
        """Of the cycles: by depth 1 .. 5, by verify rows 2 .. 6, and copies."""
        a, b = np.einsum("p,pdkrnm->dk", weights, self.drafts), np.einsum("p,padnf->d", weights, self.copies)
        total = a.sum() + b.sum()
        return (a.sum(1) + b) / total, (a.sum(0) + b) / total, b.sum() / total


# --- the estimates of a row's acceptance ----------------------------------------------------------------------------------


def logistic(x):
    return 1 / (1 + np.exp(-x))


def fit_logistic(x, y, w):
    """Weighted logistic regression on labels in [0, 1], ridge 1 on all but the intercept."""
    b, ridge = np.zeros(x.shape[1]), np.eye(x.shape[1])
    ridge[0, 0] = 1e-9
    for _ in range(30):
        p = logistic(np.clip(x @ b, -30, 30))
        h = w * np.maximum(p * (1 - p), 1e-6)
        step = np.linalg.solve((x * h[:, None]).T @ x + ridge, x.T @ (w * (y - p)) - ridge @ b)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


class Estimate:
    """The chance that row j is accepted, given that the rows before it were. kind: "keep" (KEEP_FIT, as served), "keep2" (its form,
    refitted), "lp" (the top log-probability f and the row), "head" (the sigmoid of the confidence head, nothing fitted) or "lp+head".
    coef: per depth; of lp and lp+head on [1, f, max(f, 0), row 2, row 3 or later(, head)]."""

    def __init__(self, kind, coef=None):
        self.kind, self.coef = kind, coef or {}

    def features(self, lp, head):
        lp = np.minimum(lp, -1e-6)
        if self.kind == "keep2":
            return np.stack([np.ones_like(lp), lp, np.log1p(-np.exp(lp))], -1)
        f, row = np.clip(lp - np.log1p(-np.exp(lp)), -4, 12), np.broadcast_to(np.arange(5), lp.shape)
        columns = [np.ones_like(lp), f, np.maximum(f, 0), (row == 1) * 1.0, (row >= 2) * 1.0]
        if self.kind == "lp+head":
            columns.append(np.clip(head, -8, 12))
        return np.stack(columns, -1)

    def fit(self, data, prompts, d):
        """On the text of these prompts: label A, weight the chance that the rows before were accepted."""
        if self.kind not in ("keep", "head"):
            x = self.features(data.lp[d], data.head[d])
            m = fit_rows(data, prompts, d) & np.isfinite(x).all(-1)
            self.coef[d] = fit_logistic(x[m], data.A[d][m], data.weight[d][m])
        return self

    def rows(self, data, d):
        """(on the text [position, row], behind a miss [position, missed row, row])."""
        if "head" in self.kind and not data.has_head:
            raise SystemExit("a policy needs the confidence head, which this recording lacks")
        pairs = (data.lp[d], data.head[d]), (data.off_lp[d], data.off_head[d])
        if self.kind == "keep":
            return tuple(keep_estimate(lp) for lp, _ in pairs)
        if self.kind == "head":
            return tuple(logistic(head) for _, head in pairs)
        return tuple(logistic(self.features(lp, head) @ self.coef[d]) for lp, head in pairs)


def fit_rows(data, prompts, d):
    return np.isin(data.prompt_of, prompts)[:, None] & (data.weight[d] > 0) & np.isfinite(data.A[d])


class Estimates:
    """The estimates of all depths as the replay takes them."""

    def __init__(self, data):
        self.on, self.off = np.full((6, data.n, 5), np.nan), np.full((6, data.n, 5, 5), np.nan)

    def put(self, estimate, data, d, where=slice(None)):
        on, off = estimate.rows(data, d)
        self.on[d, where], self.off[d, where] = on[where], off[where]


def thresholds(cell, v, estimate, weight):
    """Thresholds on the survival, row by row from the back: verifying row j costs cell[j] - cell[j - 1] ms and brings v * survival, and
    the option of the rows behind it. estimate, weight: of the training rows."""
    grid = np.linspace(0, 1, 401)
    tau, later = np.zeros(5), np.zeros(401)
    for j in range(len(cell) - 1, 0, -1):
        cost = cell[j] - cell[j - 1]
        gain = -cost + v * grid + later
        tau[j] = grid[np.argmax(gain > 0)] if (gain > 0).any() else 2.0
        m = np.isfinite(estimate[:, j]) & (weight[:, j] > 0)
        order = np.argsort(estimate[m, j])
        mass = np.cumsum(weight[m, j][order])
        typical = estimate[m, j][order][np.searchsorted(mass, (np.arange(200) + 0.5) / 200 * mass[-1])]
        survival = np.outer(grid, typical)
        later = np.maximum(0, -cost + v * survival + np.interp(survival, grid, later)).mean(1)
    return tau


# --- the policies -------------------------------------------------------------------------------------------------------


class Plan:
    """A policy as numbers. depth: of every block (FIXED), of the first (ADAPT, TABLE). tau [d, row]: thresholds on the survival.
    tab [d, K - 1, band], tab1 [band]: the next depth (TABLE). rel: a cycle's cost over a depth-1 cycle's by rows (ADAPT). v, cell: the ms
    a token is worth and the cell costs that the thresholds came from. head: as in Outcome."""

    def __init__(self, arm, name, depth, tau=None, estimate=None, next_depth=FIXED, width=RULE, v=0.0, cell=None, tab=None, tab1=None,
                 rel=None, head=(0.0, 0.0, 0.0)):
        self.arm, self.name, self.depth, self.estimate, self.next_depth, self.width = arm, name, depth, estimate, next_depth, width
        self.tau = np.zeros((6, 5)) if tau is None else np.asarray(tau, float)
        self.cell = np.zeros((6, 5)) if cell is None else np.asarray(cell, float)
        self.tab = np.full((6, 5, 3), depth) if tab is None else np.asarray(tab, int)
        self.tab1 = np.full(3, depth) if tab1 is None else np.asarray(tab1, int)
        self.rel = CYCLE_MS / D1_MS if rel is None else np.asarray(rel, float)
        self.v, self.head = float(v), tuple(head)

    def depths(self):
        return {ADAPT: [1, self.depth], TABLE: sorted({*TABLE_DEPTHS, self.depth})}.get(self.next_depth, [self.depth])

    def to_json(self):
        out = {k: getattr(self, k) for k in ("arm", "name", "depth", "next_depth", "width", "v", "head")}
        out |= {k: getattr(self, k).tolist() for k in ("tau", "cell", "tab", "tab1", "rel")}
        if self.estimate:
            out["estimate"] = dict(kind=self.estimate.kind, coef={str(d): c.tolist() for d, c in self.estimate.coef.items()})
        return out

    @classmethod
    def from_json(cls, x):
        x = dict(x)
        e = x.pop("estimate", None)
        return cls(**x, estimate=e and Estimate(e["kind"], {int(d): np.array(c) for d, c in e["coef"].items()}))


def adapt_rule():
    return Plan("Adapt", f"Adapt, KEEP_TAU {KEEP_TAU}", 5, np.full((6, 5), KEEP_TAU), Estimate("keep"), next_depth=ADAPT)


def estimates_of(data, plan):
    out = Estimates(data)
    for d in plan.depths():
        if d > 1 and plan.estimate:
            out.put(plan.estimate, data, d)
    return out


def play(data, plan, est, reps, seed=1, prompts=None, vals=None):
    """Replays the plan on the prompts (default: all) -> its Outcome; with next_depth EXPLORE (summed values, visits) instead."""
    if missing := [d for d in plan.depths() if d not in data.depths]:
        raise SystemExit(f"{plan.name} needs depth {missing}, recorded: {data.depths}")
    i = np.arange(len(data.recs)) if prompts is None else np.asarray(prompts)
    vals = np.zeros((6, 1)) if vals is None else vals
    drafts, copies, sums, value, visits = simulate(
        data.start[i], data.size[i], data.cap[i], data.prompt[i], data.u, est.on, est.off, data.avail, data.match, data.band, data.band_raw,
        vals, plan.width, plan.next_depth, plan.depth, plan.tau, plan.tab, plan.tab1, plan.rel, reps, seed)
    return (value, visits) if plan.next_depth == EXPLORE else Outcome(drafts, copies, sums, plan.head)


class Tuner:
    """The arms' settings on the training prompts. Each prompt's estimates, and its table of arm C, come from the other prompts; the
    thresholds, a token's value and the choice among many settings use all of them, so these gains are somewhat optimistic. The sealed
    prompts decide."""

    def __init__(self, data, costs, head=None, reps=TRAIN_REPS, seed=1):
        self.data, self.costs, self.head, self.reps, self.seed = data, costs, head, reps, seed
        self.prompts = np.arange(len(data.recs))
        self.weights = data.token_weights()
        self.cell = costs.table()
        self.level = float(np.average(costs.levels(self.prompts, costs.beta)[0], weights=data.size))
        self.known, self.tried = {}, []
        self.base = play(data, adapt_rule(), self.estimates("keep", 5), reps, seed)

    def ms(self, outcome):
        return float((outcome.ms(self.costs, self.prompts, self.costs.beta) * self.weights).sum())

    def estimates(self, kind, d):
        """Of depth d, each prompt's from the other prompts."""
        est, done = self.known.setdefault(kind, (Estimates(self.data), set()))
        if d not in done:
            if kind in ("keep", "head"):
                est.put(Estimate(kind), self.data, d)
            else:
                for i in self.prompts:
                    fitted = Estimate(kind).fit(self.data, self.prompts[self.prompts != i], d)
                    est.put(fitted, self.data, d, self.data.prompt_of == i)
            done.add(d)
        return est

    def note(self, family, plan, replay, final, constants=0.0):
        """A setting: replay(seed) its Outcome; final() its plan fitted on all prompts; constants: how many were tuned or fitted."""
        outcome = replay(self.seed)
        gain = self.ms(self.base) / self.ms(outcome) - 1
        self.tried.append(dict(family=family, arm=plan.arm, name=plan.name, gain=gain, outcome=outcome, replay=replay, final=final,
                               constants=constants))

    def replay(self, plan, est):
        return lambda seed: play(self.data, plan, est, self.reps, seed)

    def run(self):
        data, costs, deep = self.data, self.costs, [d for d in self.data.depths if d > 1]
        flat = lambda tau: np.full((6, 5), tau)
        for d in (d for d in (2, 3) if d in deep):
            plan = Plan("N", f"N: depth {d}, all verified, draft not read", d, width=FULL)
            self.note("N", plan, self.replay(plan, Estimates(data)), lambda plan=plan: plan)
        for d in (d for d in (3, 4, 5) if d in deep):
            for tau in (0.06, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.35, 0.40):
                plan = Plan("S", f"S: depth {d}, tau {tau:.2f}, KEEP_FIT", d, flat(tau), Estimate("keep"))
                self.note("S", plan, self.replay(plan, self.estimates("keep", d)), lambda plan=plan: plan, 2)
        best = max((t for t in self.tried if t["family"] == "S"), key=lambda t: t["gain"])["outcome"]
        self.rate = float(best.sums[:, 0].sum() / best.ms(costs, self.prompts, costs.beta)[0].sum())  # tokens per ms
        with_head = data.has_head and self.head is not None
        for d in (d for d in (3, 4, 5) if d in deep and with_head):
            for tau in (0.14, 0.18, 0.22, 0.26, 0.30, 0.35, 0.40, 0.45):
                plan = Plan("S", f"S: depth {d}, tau {tau:.2f}, head", d, flat(tau), Estimate("head"), head=self.head)
                self.note("S head", plan, self.replay(plan, self.estimates("head", d)), lambda plan=plan: plan, 2.5)
        if 5 in deep:
            step = np.array([costs.beta[costs.cell(5, k, 1)] + costs.beta[costs.NEXT + 4] for k in range(1, 6)])
            rel = (self.level + step) / self.level
            for kind in ("keep", "keep2"):
                for tau in (0.14, 0.18, 0.22, 0.26, 0.30, 0.35, 0.40, 0.45, 0.50):
                    name = f"R: Adapt with the new costs, tau {tau:.2f}, {'KEEP_FIT' if kind == 'keep' else 'KEEP_FIT refitted'}"
                    make = lambda e, tau=tau, name=name: Plan("R", name, 5, flat(tau), e, next_depth=ADAPT, rel=rel)
                    final = lambda make=make, kind=kind: make(Estimate(kind).fit(data, self.prompts, 5))
                    self.note("R", make(Estimate(kind)), self.replay(make(None), self.estimates(kind, 5)), final)
        for kind, constants in (("lp", 5), ("head", 0.5), ("lp+head", 6.5))[: 3 if with_head else 1]:
            head = self.head if "head" in kind else (0.0, 0.0, 0.0)
            for scale in (0.6, 0.75, 0.9, 1.0, 1.15, 1.35):
                v, tau = 1 / (self.rate * scale), np.zeros((6, 5))
                for d in deep:
                    est = self.estimates(kind, d)
                    tau[d] = thresholds(self.cell[d, :d], v, est.on[d], data.weight[d])
                    name = f"B: depth {d}, thresholds {' '.join(f'{t:.2f}' for t in tau[d, 1:d])}, {kind}, rate x{scale}"
                    plan = Plan("B", name, d, tau.copy(), v=v, cell=self.cell, head=head)
                    final = lambda name=name, kind=kind, d=d, v=v, head=head: self.final_b(name, kind, d, v, head)
                    self.note("B" if kind == "lp" else f"B {kind}", plan, self.replay(plan, est), final, d + constants)
                if kind == "lp" and set(TABLE_DEPTHS) <= set(data.depths):
                    self.tune_c(scale, v, tau, est)
        return self.tried

    def final_b(self, name, kind, d, v, head):
        estimate, tau = Estimate(kind).fit(self.data, self.prompts, d), np.zeros((6, 5))
        tau[d] = thresholds(self.cell[d, :d], v, estimate.rows(self.data, d)[0], self.data.weight[d])
        return Plan("B", name, d, tau, estimate, v=v, cell=self.cell, head=head)

    def states(self, est, tau, v):
        """Per prompt, state and next depth: the exact expected value of the next block, along replays with random depths."""
        vals = block_values(self.data.u, est.on, est.off, tau, self.cell, v)
        plan = Plan("C", "explore", 5, tau, next_depth=EXPLORE)
        return play(self.data, plan, est, self.reps, self.seed + 1, vals=vals)

    @staticmethod
    def next_depths(value, visits, kappa):
        """The best next depth by state; a state leaves the best single depth only for more than kappa standard errors."""
        base = max(TABLE_DEPTHS, key=lambda c: value[..., c].sum())
        tab, tab1 = np.full((6, 5, 3), base), np.full(3, base)
        for d in TABLE_DEPTHS:
            for k in range(d):
                for b in range(3):
                    n = visits[:, d, k, b]
                    if n.sum() < 200:
                        continue
                    pick, most = base, 0.0
                    for c in TABLE_DEPTHS:
                        x = value[:, d, k, b, c] - value[:, d, k, b, base]
                        mean = x.sum() / n.sum()
                        se = math.sqrt(((x - n * mean) ** 2).sum()) / n.sum()
                        if mean > max(kappa * se, most):
                            pick, most = c, mean
                    if d == 1:
                        tab1[b] = pick
                    else:
                        tab[d, k, b] = pick
        return tab, tab1, base

    def tune_c(self, scale, v, tau, est):
        data, tau, (value, visits) = self.data, tau.copy(), self.states(est, tau, v)
        for kappa in (0, 1, 2):
            name, plans = f"C: next depth by table (kappa {kappa}), lp, rate x{scale}", []
            for i in self.prompts:
                others = self.prompts[self.prompts != i]
                tab, tab1, base = self.next_depths(value[others], visits[others], kappa)
                plans.append(Plan("C", name, base, tau, next_depth=TABLE, tab=tab, tab1=tab1))

            def replay(seed, plans=plans):
                outs = [play(data, plan, est, self.reps, seed, [i]) for i, plan in enumerate(plans)]
                return Outcome(*(np.concatenate([getattr(o, k) for o in outs]) for k in ("drafts", "copies", "sums")))

            self.note("C", plans[0], replay, lambda name=name, v=v, kappa=kappa: self.final_c(name, v, kappa))

    def final_c(self, name, v, kappa):
        estimate, est, tau = Estimate("lp"), Estimates(self.data), np.zeros((6, 5))
        for d in (d for d in TABLE_DEPTHS if d > 1):
            estimate.fit(self.data, self.prompts, d)
            est.put(estimate, self.data, d)
            tau[d] = thresholds(self.cell[d, :d], v, est.on[d], self.data.weight[d])
        tab, tab1, base = self.next_depths(*self.states(est, tau, v), kappa)
        return Plan("C", name, base, tau, estimate, next_depth=TABLE, v=v, cell=self.cell, tab=tab, tab1=tab1)


# --- gains, the choice, the verdict -------------------------------------------------------------------------------------


def resample(kinds, draws, rng):
    """[draws, prompts] how often: of the n prompts of a kind n - 1 are drawn, which gives the variance of a mean of n."""
    out = np.zeros((draws, len(kinds)))
    for k in range(4):
        i = np.where(kinds == k)[0]
        if len(i):
            size = max(1, len(i) - 1)
            np.add.at(out, (np.arange(draws)[:, None], i[rng.integers(0, len(i), (draws, size))]), 1.0)
    return out


def gains(data, outcome, ms0, ms1, times):
    """[draws]: each kind's time per token, the kinds in the benchmark's shares. ms0, ms1: [draws or 1, prompts]."""
    a = b = 0
    for k in range(4):
        if (m := data.kind == k).any():
            tokens = times[:, m] @ outcome.sums[m, 0]
            a = a + SHARE[k] * (times[:, m] * ms0[:, m]).sum(1) / tokens
            b = b + SHARE[k] * (times[:, m] * ms1[:, m]).sum(1) / tokens
    return a / b - 1


def interval(data, base, outcome, costs, prompts, times, worlds):
    """(gain, lower, upper, with the stalls priced in, by launch): 95 %, the variances over prompts, over launches and of the head's price
    add; Welch's degrees of freedom, because there are only two or three launches (of the head's price 11, its run's prompts less one)."""
    betas, levels, divisor, launch_df = worlds
    once = np.ones((1, len(prompts)))

    def gain(beta, times=once, levels=None, more=0.0):
        return gains(data, outcome, base.ms(costs, prompts, beta, levels), outcome.ms(costs, prompts, beta, levels, more), times)

    ms, se, plain_ms = outcome.head
    g = float(gain(costs.beta)[0])
    by_launch = gain(betas, levels=levels)
    a, b = float(np.var(gain(costs.beta, times))), float(np.var(by_launch, ddof=1)) / divisor
    c = (float(gain(costs.beta, more=se)[0]) - g) ** 2 if se else 0.0
    prompt_df = max(1, sum(max(0, int((data.kind == k).sum()) - 1) for k in range(4)))
    df = (a + b + c) ** 2 / max(a * a / prompt_df + b * b / launch_df + c * c / 11, 1e-300)
    half = student.ppf(0.975, max(df, 1)) * math.sqrt(a + b + c)
    return g, g - half, g + half, float(gain(costs.plain, more=plain_ms - ms)[0]), by_launch


def summary(data, plan, outcome, base, costs, prompts, times, worlds):
    """A row of the table."""
    w = data.token_weights()
    g, lo, hi, plain, by_launch = interval(data, base, outcome, costs, prompts, times, worlds)
    p95, p99 = outcome.gaps(costs, prompts, w)
    ms = float((w * outcome.ms(costs, prompts, costs.beta)[0]).sum())
    per_cycle = float(w @ outcome.sums[:, 0] / (w @ outcome.sums[:, 1]))
    depth, rows, copies = outcome.shares(w)
    return dict(plan=plan, name=plan.name, gain=g, lo=lo, hi=hi, plain=plain, by_launch=by_launch, p95=p95, p99=p99, tok_s=1000 / ms,
                per_cycle=per_cycle, depth=depth, rows=rows, copies=copies)


def table(rows):
    out = ["| Policy | Gain, 95 % | With stalls | tok/s | Tokens per cycle | p95 / p99 ms, projected | Depth 1 .. 5, % | R 2 .. 6, % "
           "| Copies, % |",
           "|---|---:|---:|---:|---:|---:|---|---|---:|"]
    percent = lambda v: " ".join(f"{100 * x:.0f}" for x in v)
    for i, r in enumerate(rows):
        gain = f"{100 * r['gain']:+.1f} % ({100 * r['lo']:+.1f} .. {100 * r['hi']:+.1f}) | {100 * r['plain']:+.1f} %" if i else " | "
        out.append(f"| {r['name']} | {gain} | {r['tok_s']:.1f} | {r['per_cycle']:.2f} | {r['p95']:.1f} / {r['p99']:.1f} | "
                   f"{percent(r['depth'])} | {percent(r['rows'])} | {100 * r['copies']:.1f} |")
    out.append("tok/s counts the tokens of the verify cycles (the activation emits two at once); a served run counts one more.")
    return "\n".join(out)


def within(r, base, low=False):
    return r["p95"] <= P95_LOW and r["p99"] <= base["p99"] if low else r["p95"] <= P95_MAX and r["p99"] <= base["p99"] + P99_MORE


def choose(tried, base, error, low=False):
    """The fastest within the limits (low: the second choice's); within TIE of it the smallest p95; where two p95 differ by less than the
    replay's own error(a, b), the simpler arm, then fewer constants, then the faster."""
    ok = [t for t in tried if within(t, base, low)]
    if not ok:
        return None
    simple = lambda t: ("SNRBC".index(t["arm"]), t["constants"], -t["tok_s"])
    top = max(t["tok_s"] for t in ok)
    near = [t for t in ok if t["tok_s"] * (1 + TIE) >= top]
    best = min(near, key=lambda t: (t["p95"], *simple(t)))
    ahead = lambda t: t["p95"] - best["p95"]
    return min((t for t in near if ahead(t) < 1e-9 or (ahead(t) < 0.5 and ahead(t) < error(t, best))), key=simple)


def verdict(rows, first, launches):
    base, r = rows[0], next(r for r in rows if r["plan"] is first)
    held = within(r, base)
    if (r["gain"] < MIN_GAIN) != (r["plain"] < MIN_GAIN):
        call = "inconclusive: 1.5 % lies between the gain without and with the stalls, so it would rest on a few of them"
    elif r["gain"] < MIN_GAIN:
        call = "stop: the gain is below 1.5 %"
    elif r["lo"] > 0 and held and min(r["by_launch"]) > 0:
        call = "adopt"
    else:
        call = "inconclusive"
    by = ", ".join(f"{Path(n).name} {100 * g:+.1f}" for n, g in zip(launches, r["by_launch"]))
    return (f"{first.name}: {100 * r['gain']:+.1f} % (95 % {100 * r['lo']:+.1f} .. {100 * r['hi']:+.1f}), with stalls "
            f"{100 * r['plain']:+.1f} %; gap limits {'held' if held else 'NOT held'}: p95 {r['p95']:.1f} <= {P95_MAX:.0f}, p99 {r['p99']:.1f} <= "
            f"{base['p99']:.1f} + {P99_MORE:.0f}; by launch costs {by} %.\nVerdict: {call}.")


def train(data, costs, head=None, reps=TRAIN_REPS, seed=1, draws=4000):
    """Tunes, chooses and freezes. Returns (plans: "first", "second" and the best of each family, the tuner, the report)."""
    tuner = Tuner(data, costs, head, reps, seed)
    tuner.run()
    prompts, w = tuner.prompts, tuner.weights
    rng = np.random.default_rng(seed)
    worlds = costs.worlds(prompts, draws, rng)
    times = resample(data.kind, draws, rng)
    row = lambda plan, outcome: summary(data, plan, outcome, tuner.base, costs, prompts, times, worlds)
    base = row(adapt_rule(), tuner.base)
    for t in tuner.tried:
        t["p95"], t["p99"] = t["outcome"].gaps(costs, prompts, w)
        t["tok_s"] = 1000 / tuner.ms(t["outcome"])
    memo = {}

    def p95s(t):
        if t["name"] not in memo:
            memo[t["name"]] = np.array([t["replay"](1000 + k).gaps(costs, prompts, w)[0] for k in range(8)])
        return memo[t["name"]]

    error = lambda a, b: 2 * float(np.std(p95s(a) - p95s(b), ddof=1))
    chosen = {"first": choose(tuner.tried, base, error), "second": choose(tuner.tried, base, error, low=True)}
    for family in dict.fromkeys(t["family"] for t in tuner.tried):
        mine = [t for t in tuner.tried if t["family"] == family]
        chosen[family] = max([t for t in mine if within(t, base)] or mine, key=lambda t: t["gain"])
    lines, plans = [], {}
    shown = sorted((t for r, t in chosen.items() if r not in ("first", "second")), key=lambda t: -t["gain"])
    lines.append(f"Training prompts, {len(tuner.tried)} settings, the best of each family:")
    lines.append(table([base] + [row(Plan(t["arm"], t["name"], 1), t["outcome"]) for t in shown]))
    for role, t in chosen.items():
        if t is None:
            lines.append(f"No setting is within the limits of the {role} choice.")
            continue
        plan = plans[role] = t.setdefault("plan", None) or t["final"]()
        t["plan"] = plan
        if role in ("first", "second"):
            tau = ", ".join(f"{x:.4g}" for x in plan.tau[plan.depth, 1 : plan.depth])
            lines.append(f"The {role} choice: {plan.name}: {100 * t['gain']:+.1f} %, p95 / p99 {t['p95']:.1f} / {t['p99']:.1f} ms; "
                         f"refitted on all prompts, thresholds {tau}")
        check_fit(data, prompts, plan)
    return plans, tuner, "\n".join(lines)


def check_fit(data, prompts, plan):
    """A fit with an intercept per row group meets its own training rows on average; with wrong labels or weights it does not."""
    if not plan.estimate or plan.estimate.kind in ("keep", "head"):
        return
    for d in (d for d in plan.depths() if d > 1):
        est, m = plan.estimate.rows(data, d)[0], fit_rows(data, prompts, d)
        w = np.where(m, data.weight[d], 0)
        rest = np.where(m, data.A[d] - est, 0) * w
        for rows in [slice(0, d)] if plan.estimate.kind == "keep2" else [slice(0, 1), slice(1, 2), slice(2, max(d, 3))]:
            if abs(off := rest[:, rows].sum() / max(w[:, rows].sum(), 1e-9)) > 0.002:
                raise SystemExit(f"{plan.name}: the estimate misses its own training rows by {off:+.4f} at depth {d}: wrong labels or weights")


def score(data, plans, costs, prompts, reps=SCORE_REPS, draws=10000, seed=5):
    """The table's rows, the Adapt rule first."""
    rng = np.random.default_rng(seed)
    times = resample(data.kind, draws, rng)
    worlds = costs.worlds(prompts, draws, rng)
    rows, base = [], None
    for plan in [adapt_rule(), *plans]:
        outcome = play(data, plan, estimates_of(data, plan), reps, seed)
        base = base or outcome
        rows.append(summary(data, plan, outcome, base, costs, prompts, times, worlds))
    return rows


# --- the controls -------------------------------------------------------------------------------------------------------


class Checks:
    """The controls' lines; ok None is information only."""

    def __init__(self):
        self.lines, self.ok = [], True

    def add(self, ok, text):
        self.ok = self.ok and (ok is None or bool(ok))
        self.lines.append(f"{'info' if ok is None else 'ok  ' if ok else 'FAIL'} {text}")

    def report(self):
        return "Controls\n" + "\n".join(self.lines)


def live_rows(data):
    """The live cycles' verified rows: depth, position, row (from 0), accepted, the confidence shown."""
    out = []
    for r, start in zip(data.recs, data.start):
        for c in r["cycles"]:
            if c["d"] in data.depths:
                shown = c["conf"] or [np.nan] * len(c["accept"])
                out += [(c["d"], start + c["pos"], j, bit, shown[j]) for j, bit in enumerate(c["accept"])]
    a = np.array(out, float).reshape(-1, 5)
    return a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2].astype(int), a[:, 3], a[:, 4]


def z_of(bits, chance):
    return float((bits - chance).sum() / math.sqrt(max((chance * (1 - chance)).sum(), 1e-9)))


def control_live(data, checks):
    """The live cycles against the arrays recorded later at the same positions."""
    d, g, j, bit, shown = live_rows(data)
    u, a = data.u[d, g, j], data.A[d, g, j]
    m, gap = np.isfinite(u), np.abs(shown - data.lp[d, g, j])
    classes, worst, medians = 0, 0.0, [(0.0, 0, 0)]
    for depth in data.depths:
        for row in range(depth):
            here = (d == depth) & (j == row)
            k, near = m & here, gap[here & np.isfinite(gap)]
            if len(near) >= 10:
                medians.append((float(np.median(near)), depth, row + 1))
            if k.sum() >= 20 and (u[k] * (1 - u[k])).sum() >= 1:
                classes, worst = classes + 1, max(worst, abs(z_of(bit[k], u[k])))
    pooled = z_of(bit[m], u[m])
    checks.add(worst < 3 and abs(pooled) < 3, f"live accepts against u = min(1, q / p): {int(m.sum())} rows in {classes} (depth, row) "
               f"classes, largest |z| {worst:.1f}, all together {pooled:+.1f} (limits 3)")
    z = z_of(bit[m], np.clip(a[m], 0, 1))
    checks.add(abs(z) < 4, f"live accepts against the acceptance A = sum min(p, q): z {z:+.1f} (limit 4)")
    sure, accepted = int((m & (u == 0) & (bit == 1)).sum()), int((m & (bit == 1)).sum())
    checks.add(sure <= 0.005 * accepted, f"accepted although u = 0: {sure} of {accepted} (limit 0.5 %: rounding can move a token across the "
               "nucleus' edge)")
    w = max(medians)
    checks.add(w[0] < 0.05, f"live confidences against the recorded ones: largest median difference of a class {w[0]:.1e}, depth {w[1]}, "
               f"row {w[2]} (limit 0.05)")


def control_text(data, checks):
    """The text is drawn from p, so u averages to A at every row."""
    worst = (0.0, 0, 0)
    for d in data.depths:
        for j in range(d):
            x = np.nan_to_num(data.weight[d][:, j] * (data.u[d][:, j] - data.A[d][:, j]))
            if (total := float((x**2).sum())) > 1:
                worst = max(worst, (abs(float(x.sum())) / math.sqrt(total), d, j + 1))
    checks.add(worst[0] < 4, f"u against A at every position: largest |z| {worst[0]:.1f}, depth {worst[1]}, row {worst[2]} (limit 4)")


def control_miss(data, checks):
    """The recorded rows behind a miss against the live ones where a live cycle missed the same row. The live rejected draft is the recorded
    one with the known chance (q - p) / (1 - A), and then the next row shows the same confidence; chance agreement only adds. Over all rows
    behind it both are draws of one law."""
    same, chance, shift = [], [], []
    for r, start in zip(data.recs, data.start):
        for c in r["cycles"]:
            d, i, g = c["d"], c["m"], start + c["pos"]
            if d not in data.depths or i >= min(c["k"], d - 1) or not c["conf"]:
                continue
            live, recorded = np.array(c["conf"][i + 1 : d]), data.off_lp[d, g, i, i + 1 : d]
            p = (data.off_q[d, g, i, i] - data.off_p[d, g, i]) / max(1 - data.A[d, g, i], 1e-9)
            if np.isfinite(recorded).all() and np.isfinite(p):
                same.append(abs(live[0] - recorded[0]) < 0.1)
                chance.append(min(max(p, 0.0), 1.0))
                shift.append(float((keep_estimate(live) - keep_estimate(recorded)).mean()))
    if len(shift) < 20:
        checks.add(None, f"rows behind a live miss: only {len(shift)} cycles to compare")
        return
    same, chance, shift = np.array(same, float), np.array(chance), np.array(shift)
    a, b = z_of(same, chance), float(shift.mean() / max(shift.std(ddof=1), 1e-12) * math.sqrt(len(shift)))
    checks.add(a > -4 and abs(b) < 4, f"rows behind a live miss, {len(shift)} cycles: the next confidence agrees in {100 * same.mean():.0f} %, "
               f"at least {100 * chance.mean():.0f} % expected (z {a:+.1f}, limit -4); mean difference of the keep estimate {shift.mean():+.4f} "
               f"(z {b:+.1f}, limit 4)")


def control_head(data, checks, must):
    """The head is linear in the embedding of the token before the row. So at one position and row, the head behind a miss less the head on
    the text is f(token there) - f(the text's token): fitted on 80 % of the rows it must predict the others."""
    a, b, y, missing = [], [], [], 0
    for r in data.recs:
        n, x = len(r["ids"]), r["arrays"]
        for d in (d for d in data.depths if d > 1):
            behind, on = x[f"d{d}.off.head"], x[f"d{d}.head"]
            rows = np.triu(np.ones((d, d), bool), 1)
            missing += int((np.isfinite(x[f"d{d}.off.lp"]) & rows & ~np.isfinite(behind)).sum())
            missing += int((np.isfinite(x[f"d{d}.lp"]) & ~np.isfinite(on)).sum())
            for i in range(d - 1):
                for j in range(i + 1, d):
                    k = np.flatnonzero(np.isfinite(behind[:, i, j]) & np.isfinite(on[:, j]) & (np.arange(n) + j < n))
                    a.append(x[f"d{d}.off.x"][k, i, j - 1])
                    b.append(r["ids"][k + j])
                    y.append(behind[k, i, j].astype(float) - on[k, j])
    a, b, y = np.concatenate(a), np.concatenate(b), np.concatenate(y)
    n, (tokens, at) = len(y), np.unique(np.r_[a, b], return_inverse=True)
    held = np.random.default_rng(0).random(n) < 0.2
    x = csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[np.arange(n), np.arange(n)], at)), shape=(n, len(tokens)))
    seen = np.zeros(len(tokens), bool)
    seen[at[:n][~held]] = seen[at[n:][~held]] = True
    use = held & seen[at[:n]] & seen[at[n:]]
    if use.sum() < 5000:
        checks.add(False if must else None, f"head behind a miss: only {int(use.sum())} rows to test, 5000 wanted")
        return
    fitted = lsqr(x[~held], y[~held], atol=1e-10, btol=1e-10, iter_lim=5000)[0]
    error, moved = float(np.quantile(np.abs(y[use] - x[use] @ fitted), 0.99)), float((np.abs(y[use]) > 0.01).mean())
    checks.add(missing == 0 and moved > 0.5 and error < 0.01, f"head behind a miss: {int(use.sum())} rows, {missing} without a head, "
               f"{100 * moved:.0f} % differ from the text's (at least 50), error 99 % {error:.1e} (limit 0.01)")


def control_single(data, checks):
    """A of the drafts recorded in batches against single passes at some of the positions."""
    for d in data.depths:
        parts = [np.zeros(0)]
        for x in (r["arrays"] for r in data.recs if f"d{d}.single_A" in r["arrays"]):
            parts.append((x[f"d{d}.single_A"].astype(float) - x[f"d{d}.A"][x["single.s"]].astype(float)).ravel())
        x = np.concatenate(parts)
        x = x[np.isfinite(x)]
        off = x.mean() if len(x) else 0.0
        checks.add(abs(off) < 0.003 if len(x) >= 50 else None, f"A of single against batched drafts, depth {d}: {len(x)} rows, mean difference "
                   f"{off:+.4f} (limit 0.003)")


def control_costs(costs, checks):
    """Do the costs add up over the cell and the next depth?"""
    rest, x, bad = costs.rest(costs.beta)[costs.on], costs.x[costs.on], []
    cell, following = x[:, :50].argmax(1), x[:, 50:55].argmax(1)
    noise = np.median(np.abs(rest)) * 1.4826
    for c in range(50):
        for n in range(5):
            m = (cell == c) & (following == n)
            if m.sum() >= 20 and abs(off := float(np.median(rest[m]))) > max(0.3, 3.5 * 1.25 * noise / math.sqrt(m.sum())):
                bad.append(f"{cell_name(c)}, next {n + 1}: {off:+.2f} ms")
    checks.add(None if bad else True, "costs add up over cell and next depth" + (f", but not for {'; '.join(bad[:8])}" if bad else " to 0.3 ms"))
    c = max((c for c in range(50) if costs.count[c] >= MIN_CELL), key=lambda c: abs(costs.stall[c]), default=0)
    checks.add(None, f"stalls that Huber's weights set aside: at most {costs.stall[c]:+.2f} +- {costs.stall_se[c]:.2f} ms ({cell_name(c)})")


def control_served(data, outcome, log, checks):
    """The replayed Adapt rule against its served cycles on the same 12 prompts (another text of each), prompt by prompt. log: rank 0's of a
    launch of tools/decode-profile.py, its requests in the workload's order after two warm-ups."""
    order = [f"short-{i}" for i in range(8)] + [f"long-{i}" for i in range(4)]
    ids = [r["id"] for r in data.recs]
    served = [json.loads(line)["trace"] for line in open(log, errors="replace") if line.startswith('{"event":"dspark_request"')][2:]
    if len(served) != 12 or sorted(ids) != sorted(order):
        raise SystemExit(f"--served wants the 12 prompts of tools/decode-profile.py; the log has {len(served)}, the recording {ids}")
    traces = []
    for case, cap in zip(ids, data.cap):  # up to the recording's length: later in a text the rule is at depth 1 more often
        t = np.array([c[:3] for c in served[order.index(case)]], float)
        before = np.r_[0, np.cumsum(t[:, 2] + 1)[:-1]]
        t = t[before < cap - 2]
        t[-1, 2] = min(t[-1, 2], cap - 2 - before[len(t) - 1] - 1)
        traces.append(t)
    cycles = outcome.sums[:, 1]
    for name, a, b in (("share of depth 1", outcome.drafts[:, 0].sum((1, 2, 3, 4)) / cycles, [(t[:, 0] == 1).mean() for t in traces]),
                       ("tokens per cycle", outcome.sums[:, 0] / cycles, [(t[:, 2] + 1).mean() for t in traces])):
        x = np.array(b) - a
        z = x.mean() / max(x.std(ddof=1) / math.sqrt(len(x)), 1e-9)
        checks.add(abs(z) < 3.1, f"the Adapt rule's {name}: replayed {np.mean(a):.3f}, served {np.mean(b):.3f}, t over prompts {z:+.1f} "
                   "(limit 3.1)")


def calibration(data, plan, checks):
    """On prompts the fit has not seen: acceptance less estimate by row, over the rows a cycle reaches."""
    for d in (d for d in plan.depths() if d > 1 and plan.estimate):
        m, est = fit_rows(data, np.arange(len(data.recs)), d), plan.estimate.rows(data, d)[0]
        w = np.where(m & np.isfinite(est), data.weight[d], 0)
        off = [float((np.where(w > 0, data.A[d] - est, 0) * w)[:, j].sum() / max(w[:, j].sum(), 1e-9)) for j in range(d)]
        checks.add(None, f"{plan.name}: acceptance less estimate at depth {d}, by row: {' '.join(f'{x:+.3f}' for x in off)}")


def common_checks(data, runs, checks, head=True):
    for run in runs:
        bad = rank_differences(run)
        checks.add(not bad, f"{Path(run).name}: the ranks agree and the digests hold{': not in ' + ', '.join(bad[:6]) if bad else ''}")
    control_live(data, checks)
    control_text(data, checks)
    control_miss(data, checks)
    if data.has_head:
        control_head(data, checks, head)
    control_single(data, checks)


# --- the price of the confidence head -----------------------------------------------------------------------------------


def head_price(recs):
    """What the head costs a cycle at depth > 1, from live cycles whose deeper blocks carry it at random. Its time can fall into the cycle
    that drafts the block and into the one that reads it before the verify: both switches are fitted, the price is their sum. A block whose
    draft is not read has its head only logged, a column of its own. `mean`: by least squares, stalls included. The error: jackknife over
    prompts."""
    x, y, who, on = [], [], [], []
    for i, r in enumerate(recs):
        for c, following in zip(r["cycles"][1:], r["cycles"][2:]):
            if c["ms_period"] is None or not c["prepared"]:
                continue
            row = Costs.row(c)
            row[[int(Costs.cell(1, 1, 1)), Costs.NEXT]] = 0
            row[Costs.FILL] = c["head"] and not c["read"]  # that column is free here
            x.append(row)
            y.append(c["ms_period"])
            who.append(i)
            on.append((bool(c["head"]), bool(following["head"]), c["d"], following["d"], bool(c["read"])))
    x, y, who, on = np.array(x), np.array(y, float), np.array(who), np.array(on, int)
    here, drafted = on[(on[:, 2] > 1) & (on[:, 4] == 1), 0], on[on[:, 3] > 1, 1]
    even = all(0.3 < v.mean() < 0.7 and min((v == k).sum() for k in (0, 1)) >= 200 for v in (here, drafted))
    if on[on[:, 2] == 1, 0].any() or not even:
        raise SystemExit("the head is not on in a random half of the blocks deeper than 1")
    switches = np.column_stack([on[:, 0] * on[:, 4], on[:, 1]]).astype(float)

    def fit(keep, robust=True):
        z = np.column_stack([who[keep] == i for i in np.unique(who[keep])] + [x[keep][:, x[keep].any(0)], switches[keep]]).astype(float)
        w, t = np.ones(len(z)), y[keep]
        for _ in range(20 if robust else 1):
            b = np.linalg.solve((z * w[:, None]).T @ z + 1e-9 * np.eye(z.shape[1]), z.T @ (w * t))
            e = t - z @ b
            w = np.minimum(1, 1.345 * 1.4826 * np.median(np.abs(e)) / np.maximum(np.abs(e), 1e-9))
        return b[-2:]

    every, n = np.ones(len(y), bool), len(recs)
    verified, drafting = fit(every)
    left_out = np.array([fit(who != i).sum() for i in range(n)])
    se = math.sqrt((n - 1) / n * ((left_out - left_out.mean()) ** 2).sum())
    mean = max(0.0, float(fit(every, False).sum()))
    return dict(ms=max(0.0, float(verified + drafting)), se=se, mean=mean, verified=float(verified), drafted=float(drafting), cycles=len(y))


def control_live_head(recs, training, checks):
    """The head as the live cycles read it against the one recorded at the same position of the same text, where the row saw only accepted
    drafts."""
    by, gap = {tuple(r["prompt"].tolist()): r for r in training}, []
    for r in recs:
        q = by.get(tuple(r["prompt"].tolist()))
        if q is None:
            continue
        n = min(len(r["ids"]), len(q["ids"]))
        same = n if (r["ids"][:n] == q["ids"][:n]).all() else int(np.argmax(r["ids"][:n] != q["ids"][:n]))
        for c in r["cycles"]:
            for j, v in enumerate(c.get("head_live") or []):
                if j <= c["m"] and c["pos"] + j < same and np.isfinite(recorded := q["arrays"][f"d{c['d']}.head"][c["pos"], j]):
                    gap.append(abs(v - recorded))
    median = float(np.median(gap)) if gap else math.nan
    checks.add(len(gap) >= 100 and median < 0.1, f"live head against the recorded one: {len(gap)} rows (at least 100), median difference "
               f"{median:.3f} (limit 0.1)")


# --- the commands -------------------------------------------------------------------------------------------------------


def stop_unless(checks, what):
    print(checks.report(), flush=True)
    if not checks.ok:
        raise SystemExit(f"A control failed: no {what} is given.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("command", nargs="?", choices=("controls", "price", "train", "score"))
    p.add_argument("runs", nargs="*")
    p.add_argument("--train", nargs="+", default=[], metavar="RUN")
    p.add_argument("--sealed", nargs="+", default=[], metavar="RUN")
    p.add_argument("--frozen")
    p.add_argument("--price")
    p.add_argument("--served", metavar="LOG")
    p.add_argument("--out")
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    numba.set_num_threads(min(a.threads, numba.config.NUMBA_NUM_THREADS))
    wanted = dict(price=a.runs and a.train and a.out, train=a.runs and a.out, controls=a.runs, score=a.train and a.sealed and a.frozen)
    if a.self_test:
        return self_test()
    if not a.command or not wanted[a.command]:
        p.error("see the usage above")
    checks, rng, start = Checks(), np.random.default_rng(0), time.time()
    if a.command == "price":
        recs = read_runs(a.runs, anchors=False)
        control_live_head(recs, read_runs(a.train), checks)
        stop_unless(checks, "price")
        x = head_price(recs)
        print(f"The confidence head costs {x['ms']:.3f} +- {x['se']:.3f} ms per cycle at depth > 1 ({x['verified']:+.3f} where its block is "
              f"verified, {x['drafted']:+.3f} where it is drafted; {x['cycles']} cycles), {x['mean']:.3f} with stalls.")
        Path(a.out).write_text(json.dumps(x, indent=1) + "\n")
        return
    if a.command in ("controls", "train"):
        recs = read_runs(a.runs)
        data = Data(recs)
        costs = Costs(recs)
        common_checks(data, a.runs, checks, a.command == "train")
        control_costs(costs, checks)
        if a.served:
            control_served(data, play(data, adapt_rule(), estimates_of(data, adapt_rule()), SCORE_REPS), a.served, checks)
        print(costs.report(rng))
        stop_unless(checks, "policy number")
        if a.command == "train":
            head = json.loads(Path(a.price).read_text()) if a.price else None
            plans, tuner, report = train(data, costs, head and (head["ms"], head["se"], head["mean"]))
            print(report if head or not data.has_head else report + "\nWithout --price the settings with the confidence head are left out.")
            Path(a.out).write_text(json.dumps({k: v.to_json() for k, v in plans.items()}, indent=1) + "\n")
            print(f"Frozen in {a.out}, sha256 {hashlib.sha256(Path(a.out).read_bytes()).hexdigest()}.")
    else:
        plans = {k: Plan.from_json(v) for k, v in json.loads(Path(a.frozen).read_text()).items()}
        training, sealed = read_runs(a.train), read_runs(a.sealed)
        read_twice = {tuple(r["prompt"].tolist()) for r in training} & {tuple(r["prompt"].tolist()) for r in sealed}
        if read_twice or "first" not in plans:
            raise SystemExit("a sealed prompt is a training prompt" if read_twice else "no first choice was frozen")
        data, costs = Data(sealed), Costs(training + sealed, priced={r["launch"] for r in sealed})
        common_checks(data, a.sealed, checks)
        control_costs(costs, checks)
        unique = {}  # the first and the second choice are also their families' best or stand alone: each plan once
        for role in ("first", "second", *plans):
            if role in plans:
                unique.setdefault(plans[role].name, plans[role])
        for plan in unique.values():
            calibration(data, plan, checks)
        print(costs.report(rng))
        stop_unless(checks, "policy number")
        rows = score(data, list(unique.values()), costs, len(training) + np.arange(len(sealed)))
        print(table(rows))
        print(verdict(rows, plans["first"], sorted(set(costs.launch))))
    print(f"{time.time() - start:.0f} s")


# --- the self-test ------------------------------------------------------------------------------------------------------


def made_up(rng, kinds, n=320, launch="made-up", head_ms=None, tokens=150):
    """A recording with known laws: a row's acceptance is a function of its confidence and head, a cycle's time the sum of known costs."""
    of_token = np.random.default_rng(7).normal(size=tokens)  # what the token before a row adds to its head
    recs = []
    for number, kind in enumerate(kinds):
        ids, x = rng.integers(0, tokens, n), {"raw_lp": np.log(rng.uniform(0.3, 1, n)), "single.s": np.arange(3, n - 9, 7)}
        for d in (1, 3, 4, 5):
            logit, head = rng.normal(1.0, 1.2, (n, d)), rng.normal(0.8, 1.0, (n, d))
            accept = np.clip(logistic(-0.1 + 0.5 * logit + 0.6 * head), 0.02, 0.98)
            half, u = np.minimum(np.minimum(accept, 1 - accept), 0.1), rng.random((n, d))
            u = np.where(u < accept - half, 1.0, np.where(u < accept + half, 0.5, 0.0))  # a mean of `accept`
            draft, off = rng.integers(0, tokens, (n, d, d)), rng.normal(0.5, 1.2, (n, d, d))
            q = np.full((n, d, d), np.nan)
            q[:, np.arange(d), np.arange(d)] = 0.05 + 0.5 * (1 - accept)
            off_head = np.full((n, d, d), np.nan)
            for i in range(d):
                for j in range(i + 1, d):
                    k = np.arange(n - j)
                    off_head[k, i, j] = head[k, j] + of_token[draft[k, i, j - 1]] - of_token[ids[k + j]]
            arrays = {"lp": np.log(logistic(logit)), "p_t": np.full((n, d), 0.5), "q_t": 0.5 * u, "A": accept, "head": head, "off.x": draft,
                      "off.lp": np.where(np.isfinite(off_head), np.log(logistic(off)), np.nan), "off.q_x": q, "off.p_x": np.full((n, d), 0.05),
                      "off.head": off_head}
            for name in ("lp", "p_t", "q_t", "A", "head", "off.p_x"):
                for j in range(1, d):
                    arrays[name][n - j :, j] = np.nan  # the text ends
            x |= {f"d{d}.{k}": v for k, v in arrays.items()} | {f"d{d}.single_A": accept[x["single.s"]]}
        x = {k: np.asarray(v, np.int32 if v.dtype.kind == "i" else np.float32) for k, v in x.items()}
        recs.append(dict(id=f"{kind}-{number}", kind=kind, launch=launch, cap=n, depths=[1, 3, 4, 5], arrays=x, ids=ids, cycles=[],
                         prompt=rng.integers(0, tokens, 200)))
        recs[-1]["cycles"] = made_up_cycles(rng, recs[-1], 16 + number, head_ms)
    return recs


def true_ms(d, k, read, following, miss):
    return 1.5 * (d > 1) + 2.0 * (k - 1) - 0.3 * (d > 1 and not read) + 0.4 * (following - 1) + 0.2 * miss


def made_up_cycles(rng, rec, level, head_ms):
    out, s, d, on = [], 1, 5, False
    x, n = rec["arrays"], len(rec["ids"])
    while s < n - 1:
        k, read, following = int(rng.integers(1, d + 1)), bool(d > 1 and rng.random() < 0.85), int(rng.choice([1, 3, 4, 5]))
        lp, u = x[f"d{d}.lp"][s].astype(float), x[f"d{d}.q_t"][s] / x[f"d{d}.p_t"][s]
        accept = []
        while len(accept) < k and (not accept or accept[-1]):
            accept.append(int(rng.random() < u[len(accept)]))
        m, shown = sum(accept), lp.copy()
        if m < k:  # behind the miss: the recorded rows half of the time, else other ones
            shown[m + 1 :] = x[f"d{d}.off.lp"][s, m, m + 1 :] if rng.random() < 0.6 else np.log(logistic(rng.normal(0.5, 1.2, d - m - 1)))
        next_on = head_ms is not None and following > 1 and rng.random() < 0.5
        ms = level + true_ms(d, k, read, following, m < k) + rng.normal(0, 0.3) + 15 * (rng.random() < 0.01) + (head_ms or 0) * next_on
        c = dict(prompt=rec["id"], cycle=len(out), pos=s, d=d, k=k, next=following, read=read, prepared=True, m=m, accept=accept,
                 ms_period=float(ms), conf=[float(v) for v in shown] if read and np.isfinite(shown).all() else [])
        if head_ms is not None:
            c |= dict(head=on, head_live=[float(v) for v in x[f"d{d}.head"][s]] if on and read else [])
        out.append(c)
        s, d, on = s + m + 1, following, next_on
    return out


def write_run(recs, folder):
    """As the recorder writes it, both ranks."""
    for rank in (0, 1):
        d = Path(folder) / f"rank{rank}"
        d.mkdir(parents=True)
        prompts = [dict(id=r["id"], set=r["kind"], cap=r["cap"], prompt_ids=r["prompt"].tolist(), ids=r["ids"].tolist()) for r in recs]
        (d / "prompts.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prompts))
        cycles = [c | dict(ms_period=c["ms_period"] + rank) for r in recs for c in r["cycles"]]
        (d / "cycles.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cycles))
        for r in recs:
            blob, arrays = b"", []
            for name, v in r["arrays"].items():
                part, dtype = v.tobytes(), {"i": "i32", "f": "f32"}[v.dtype.kind]
                arrays.append(dict(name=name, dtype=dtype, shape=v.shape, offset=len(blob), sha256=hashlib.sha256(part).hexdigest()))
                blob += part
            (d / f"anchors-{r['id']}.json").write_text(json.dumps(dict(depths=r["depths"], arrays=arrays)))
            if rank == 0:
                (d / f"anchors-{r['id']}.bin").write_bytes(blob)


def exact(data, est, plan, i):
    """(cycles, accepted drafts) expected of a fixed-depth plan on text i without copies, by recursion from the end of the text."""
    n, start, d = int(data.size[i]), int(data.start[i]), plan.depth
    cycles, accepted = np.zeros(n + 8), np.zeros(n + 8)
    for s in range(n - 2, 0, -1):
        reach = 1.0
        cycles[s] = 1
        for miss in range(d + 1):
            u = float(np.nan_to_num(data.u[d, start + s, miss])) if miss < d else 0.0  # past the end of the text there is no row
            chance, reach = reach * (1 - u), reach * u
            if chance == 0:
                continue
            p = np.r_[est.on[d, start + s, : miss + 1], est.off[d, start + s, miss, miss + 1 :]] if miss < d else est.on[d, start + s]
            k = d if plan.width == FULL else decide(RULE, d, p[:5].copy(), plan.tau[d])
            m = min(miss, k, n - 2 - s)
            cycles[s] += chance * cycles[s + m + 1]
            accepted[s] += chance * (m + accepted[s + m + 1])
    return cycles[1], accepted[1]


def self_test():
    import copy
    import tempfile

    started = time.time()
    # the serving rules
    p = np.array([0.9, 0.5, 0.9, 0.9, 0.0])
    widths = [(1, [0, 9, 9, 9, 9]), (4, [0, 0.4, 0.45, 0.3, 0]), (4, [0, 0.4, 0.3, 0.3, 0])]  # the second: row 4 would pass, row 3 does not
    assert [decide(RULE, d, p, np.array(tau, float)) for d, tau in widths] == [1, 2, 4]
    avg, st, depths = np.zeros(3), np.zeros(7, np.int64), []
    adapt_start(avg, st, 5)
    for _ in range(16 + 32 + 8 + 64):  # nothing is ever accepted: 16 cycles, the drop, a probe of 8 after 32, the next after 64
        depths.append(int(st[0]))
        adapt_observe(avg, st, 5, CYCLE_MS / D1_MS, depths[-1], 3 if depths[-1] == 5 else 2, 0)
    assert depths == [5] * 16 + [1] * 32 + [5] * 8 + [1] * 64 and st[0] == 5
    ids = np.r_[np.arange(40), np.arange(10, 40)]  # after 12 repeated tokens the rest can be copied
    avail, match = np.zeros(30, np.int64), np.zeros(30, np.int64)
    copy_table(ids, 40, avail, match)
    assert avail[:11].max() == 0 and avail[11] == match[11] == 7 and match[28] == 1

    rng = np.random.default_rng(3)
    recs = made_up(rng, ["code"] * 4 + ["prose"] * 4 + ["4.6k"] * 2 + ["16.6k"] * 2)
    with tempfile.TemporaryDirectory() as tmp:
        write_run(recs, Path(tmp) / "run")
        back = read_runs([Path(tmp) / "run"])
        assert [r["kind"] for r in back] == [r["kind"] for r in recs] and rank_differences(Path(tmp) / "run") == []
        assert all(np.array_equal(a["arrays"][k], b["arrays"][k], equal_nan=True) for a, b in zip(recs, back) for k in a["arrays"])
        path = Path(tmp) / f"run/rank0/anchors-{recs[2]['id']}.bin"
        path.write_bytes(b"\x01" + path.read_bytes()[1:])
        assert rank_differences(Path(tmp) / "run") == [f"anchors-{recs[2]['id']}.json: raw_lp"]
        try:
            read_runs([Path(tmp) / "run"] * 2)
            raise AssertionError("a run given twice passed")
        except SystemExit:
            pass

    # the replay against the exact expectation, with and without a width rule
    data = Data(recs)
    for plan in (Plan("B", "rule", 4, np.tile([0, 0.5, 0.26, 0.3, 0], (6, 1)), Estimate("head")), Plan("N", "all", 3, width=FULL)):
        est = estimates_of(data, plan)
        outcome = play(data, plan, est, 400)
        for i in range(3):
            want, got = exact(data, est, plan, i), outcome.sums[i, 1:]
            assert abs(got[0] / want[0] - 1) < 0.01 and abs(got[1] / want[1] - 1) < 0.02, (got, want)

    # the costs, whose levels and stalls must not leak into them
    costs = Costs(recs)
    for d, k in ((3, 2), (4, 1), (4, 4), (5, 5)):
        got, want = costs.beta[costs.cell(d, k, 1)], true_ms(d, k, True, 1, False)
        assert abs(got - want) < 0.35, (d, k, got, want)

    # every control holds on the recording and fails on a planted fault
    def failing(change, must=True):
        broken = copy.deepcopy(recs)
        change(broken)
        checks = Checks()
        for control in (control_live, control_text, control_miss, control_single):
            control(Data(broken), checks)
        control_head(Data(broken), checks, must)
        return [line for line in checks.lines if line.startswith("FAIL")]

    def each(name, f):
        def change(broken):
            for r in broken:
                r["arrays"][name] = np.asarray(f(r["arrays"][name].copy()), r["arrays"][name].dtype)
        return change

    def flip(broken):
        for c in (c for r in broken for c in r["cycles"][::5]):
            c["accept"][-1] ^= 1

    noise = np.random.default_rng(0)
    assert failing(lambda broken: None) == []
    for change, control in ((flip, "live accepts against u"),
                            (each("d4.A", lambda x: np.minimum(x * 1.15, 1)), "u against A at every position"),
                            (each("d5.lp", lambda x: np.roll(x, 1, 0)), "live confidences"),
                            (each("d5.off.lp", lambda x: x * 0.3), "rows behind a live miss"),
                            (each("d4.off.head", lambda x: x + noise.normal(0, 0.1, x.shape)), "head behind a miss"),
                            (each("d3.single_A", lambda x: x + 0.01), "A of single against batched drafts, depth 3")):
        assert any(control in line for line in failing(change)), control

    # the head's price
    priced = made_up(rng, ["code"] * 8, 900, head_ms=0.5)
    x = head_price(priced)
    assert abs(x["ms"] - 0.5) < 0.15 and 0 < x["se"] < 0.15, x

    # training: the thresholds of a cheap world reach deeper; the choice and the verdict
    plans, tuner, report = train(data, costs, (0.05, 0.05, 0.05), reps=4, draws=300)
    assert plans["first"].arm in "SRBC" and "| Adapt" in report
    again = Plan.from_json(json.loads(json.dumps(plans["first"].to_json())))
    a, b = (play(data, plan, estimates_of(data, plan), 8).sums for plan in (plans["first"], again))
    assert np.array_equal(a, b)
    head_rows = tuner.estimates("head", 4).on[4]
    cheap, dear = (thresholds(ms * np.arange(4), 9.0, head_rows, data.weight[4])[1:4] for ms in (1.0, 4.0))
    assert (cheap < dear).all()
    made = lambda name, arm, tok_s, p95, constants=0: dict(name=name, arm=arm, tok_s=tok_s, p95=p95, p99=27.0, constants=constants)
    base, exactly = dict(p95=23.0, p99=27.0), lambda a, b: 0.0
    several = [made("fastest", "C", 110.0, 27.0), made("near", "B", 109.5, 26.0), made("slow", "S", 105.0, 20.0),
               made("over", "B", 130.0, 31.0)]
    assert choose(several, base, exactly)["name"] == "near" and choose(several, base, exactly, low=True)["name"] == "slow"
    assert choose(several + [made("simple", "S", 109.2, 26.01)], base, lambda a, b: 0.05)["name"] == "simple"
    first = plans["first"]
    row = lambda **kw: dict(plan=first, gain=0.04, lo=0.02, hi=0.06, plain=0.04, p95=26.0, p99=27.0, by_launch=[0.03, 0.05]) | kw
    say = lambda **kw: verdict([base | dict(plan=None), row(**kw)], first, ["a", "b"]).rsplit("Verdict: ", 1)[1].split(":")[0].rstrip(".")
    assert [say(), say(gain=0.01, plain=0.01)] == ["adopt", "stop"]
    assert {say(lo=-0.01), say(p95=31.0), say(by_launch=[0.03, -0.01]), say(plain=0.01)} == {"inconclusive"}

    # scoring: the Adapt rule against itself gains nothing; three launches with other costs widen the interval
    more = [r for launch in ("second", "third") for r in made_up(rng, [*KINDS, *KINDS], 200, launch)]
    sealed, all_costs = Data(more), Costs(recs + more, priced={"second", "third"})
    rows = score(sealed, [adapt_rule(), first], all_costs, len(recs) + np.arange(len(more)), reps=20, draws=300)
    assert abs(rows[1]["gain"]) < 1e-12 and rows[2]["lo"] < rows[2]["gain"] < rows[2]["hi"] and len(rows[2]["by_launch"]) == 3
    print(f"self-test ok, {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
