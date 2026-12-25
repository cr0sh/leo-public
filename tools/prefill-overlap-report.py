#!/usr/bin/env python3
"""Attribute every GPU-idle ms of a traced served prefill to one cause per rank, and report the TP (JACCL
all_sum / all_gather) part by cause, pair class and length, measured against a bandwidth projection.

Input: a run dir of `leoctl serve` with LEO_TIMELINE=1 LEO_TIMELINE_PASSES=1 (rank{0,1}/native-timeline.jsonl and
serve-timeline.jsonl; rows in crates/leo-mlx-sys/cpp/tp/timeline.h). Traced numbers are not timings.

Clock alignment (rank 1 -> rank 0, t0 = t1 + offset): every TpAllSum handshake (tpc_post on one rank, tpc_recv_cqe
of the same seq on the other) bounds the offset from both sides, as tools/timeline-report.py does. Handshakes come in
bursts (decode); each burst gives an interval, the offset between bursts is interpolated linearly (drift). Each
JACCL call then checks it: the k-th receive completion of a call on one rank cannot precede the k-th send post of
the same call on the other (order statistics; no wire or wr_id matching needed). The reported uncertainty is the
burst half-width plus the largest violation of a JACCL bound by the interpolated offset.

Attribution, per rank and prefill slice. Non-busy = slice time with no gpu_compute_pass. MLX runs collectives and
Engram row ops in FIFO order on one CPU stream; the state of that stream labels each non-busy ms exactly once:
- collective running [s, e): peer-late [s, P) with P = max(s, the peer's call start, aligned), split by what the
  peer was doing (its Engram row op or hash; waiting for its own GPU input; an earlier collective; else host);
  host head [P, first post); wire floor [.., +bytes/BW_floor); wire beyond floor [.., last recv CQE); host tail
  [last recv CQE, e) (final reduce, drain, return);
- Engram row op or hash running: Engram (never TP);
- stream idle: signal latency from the end of the previous op to the end of the idle period it falls in (TP
  after a collective, Engram after a row op); any other idle time: other (host encode, scheduling).
"Queued" marks ms during which a later collective's input was already ready (FIFO queue behind the running op).
TP transport (C1) = host head + wire floor + wire beyond floor + host tail + signal latency after collectives +
peer-late whose peer cause is an earlier collective. Peer-late for other causes is skew: the peer's critical path.

Pair class of each sum, from pipeline.rs `schedule` (two chunks in flight, lag 1; served slices of at most 4
4096-row chunks): full pair (both chunks 4096 rows), short partner (4096 + a shorter last chunk, each side),
unpaired halves (a slice's first two and last two halves), tail slice (a one-chunk slice).

Projection per sum: |[P, P + bytes/BW] ∩ non-busy| (what a pure wire at BW would leave exposed, given the GPU work
that actually ran then; static, not causal), against the measured transport exposure |[P, e) ∩ non-busy|.

A capture with holes (timeline_overflow or timeline_limit rows, dropped or invalid compute passes, no compute-pass
timestamps, not finalized) is refused: a missing pass would count as GPU idle. --allow-incomplete reports anyway,
with a warning on stderr and at the top of the report.

Usage: prefill-overlap-report.py RUN_DIR [--requests 4,5,6] [--json OUT] [--md OUT] [--cache DIR]
                                 [--allow-incomplete] | --self-test
The markdown report holds the per-request cause table. The --json records give labels per request and rank;
class, rows, bytes, exposure and projections per sum; and queue times per gather. For results, see
docs/design.md, "Cumulative prefill and exposed TP sums" under "Decisions and negative results".
"""
import argparse, bisect, json, os, pickle, re, statistics, sys
from collections import defaultdict

LAYERS, CHUNK, LAG, ACTIVE = 40, 4096, 1, 2
CAPTURE = ("timeline_start", "timeline_overflow", "timeline_limit", "timeline_pass_start", "timeline_pass_drop",
           "timeline_pass_invalid", "timeline_pass_end", "timeline_end")
KEEP = {"gpu_compute_pass", "jaccl_all_sum", "jaccl_all_gather", "jaccl_post_send", "jaccl_recv_cqe", "engram_rows",
        "engram_hash", "cpu_fence_wait", "cpu_event_wait", "cpu_event_signal", "cpu_fence_set", "gpu_fence_update",
        "gpu_event_signal", "gpu_command_buffer", "gpu_commit", "gpu_event_wait", "gpu_fence_wait", "tpc_post",
        "tpc_recv_cqe"} | set(CAPTURE)
RX = re.compile(rb'"start_ns":(\d+),"end_ns":(\d+),"id":(\d+),"bytes":(\d+),"aux":(\d+)')
TP_LABELS = ("host head", "wire floor", "wire beyond floor", "host tail", "signal after collective",
             "peer-late: earlier collective")
SKEW_LABELS = ("peer-late: peer GPU (input not ready)", "peer-late: peer Engram", "peer-late: peer host/other")
OTHER_LABELS = ("Engram row op", "signal after row op", "stream idle before row op", "GPU late after release",
                "other (stream idle)")
SIGNAL_MAX = 1_000_000  # ns: the longest wake from a CPU signal to the GPU counted as signal latency
LABELS = TP_LABELS + SKEW_LABELS + OTHER_LABELS


# ---------------------------------------------------------------- loading

def load(run, cache=None):
    path = os.path.join(cache, os.path.basename(run.rstrip("/")) + ".pkl") if cache else None
    if path and os.path.exists(path):
        D = pickle.load(open(path, "rb"))
        if all(KEEP <= set(D[r]["R"]) for r in (0, 1)):  # else a cache of an older row set: parse again
            return D
    D = {}
    for r in (0, 1):
        rows = {k: [] for k in KEEP}
        with open(os.path.join(run, f"rank{r}", "native-timeline.jsonl"), "rb") as f:
            for line in f:
                n = line[9:line.index(b'"', 9)].decode()
                if n in rows:
                    rows[n].append(tuple(int(x) for x in RX.search(line).groups()))
        for v in rows.values():
            v.sort()
        serve = [json.loads(l) for l in open(os.path.join(run, f"rank{r}", "serve-timeline.jsonl"))
                 if '"serve_prefill_slice"' in l]
        D[r] = dict(R=rows, slices=serve)
    if path:
        os.makedirs(cache, exist_ok=True)
        pickle.dump(D, open(path, "wb"))
    return D


def completeness(D):
    """Why the capture is not complete, per rank (empty: complete). Rows are (start, end, id, bytes, aux) as in
    timeline.h."""
    bad = []
    for r in (0, 1):
        R = D[r]["R"]
        for name, what in (("timeline_overflow", "ring overflow: events dropped"),
                           ("timeline_limit", "event limit reached: recording stopped"),
                           ("timeline_pass_drop", "encoders left unsampled: compute passes missing"),
                           ("timeline_pass_invalid", "compute passes failed their checks")):
            if R[name]:
                bad.append(f"rank {r}: {len(R[name])} {name} rows ({what})")
        if not R["timeline_pass_start"] or R["timeline_pass_start"][0][2] != 1:
            bad.append(f"rank {r}: no compute-pass timestamps (needs LEO_TIMELINE_PASSES=1 on a supported device)")
        if R["timeline_pass_end"] and (R["timeline_pass_end"][-1][3] or R["timeline_pass_end"][-1][4]):
            e = R["timeline_pass_end"][-1]
            bad.append(f"rank {r}: timeline_pass_end reports {e[3]} encoders dropped, {e[4]} invalid passes")
        if not R["timeline_end"]:
            bad.append(f"rank {r}: no timeline_end row (capture not finalized)")
        elif R["timeline_end"][-1][4]:
            bad.append(f"rank {r}: timeline_end reports {R['timeline_end'][-1][4]} events dropped")
    return bad


# ---------------------------------------------------------------- interval helpers

def union(iv):
    out = []
    for a, b in sorted(iv):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def complement(u, lo, hi):
    out, cur = [], lo
    for a, b in u:
        if b <= lo or a >= hi:
            continue
        if a > cur:
            out.append([cur, a])
        cur = max(cur, b)
    if cur < hi:
        out.append([cur, hi])
    return out


class Cover:
    """Sorted disjoint intervals with fast |[a, b) ∩ cover|."""

    def __init__(self, iv):
        self.iv = union(iv)
        self.starts = [a for a, _ in self.iv]
        self.cum = [0]
        for a, b in self.iv:
            self.cum.append(self.cum[-1] + b - a)

    def _upto(self, t):  # |(-inf, t) ∩ cover|
        i = bisect.bisect_right(self.starts, t)
        if i == 0:
            return 0
        a, b = self.iv[i - 1]
        return self.cum[i - 1] + min(b, t) - a

    def measure(self, a, b):
        return self._upto(b) - self._upto(a) if b > a else 0

    def containing(self, t):  # interval containing t (a <= t < b), or None
        i = bisect.bisect_right(self.starts, t) - 1
        return self.iv[i] if i >= 0 and self.iv[i][1] > t else None


def within(rows, a, b):
    i = bisect.bisect_left(rows, (a,))
    j = bisect.bisect_right(rows, (b, 1 << 62))
    return rows[i:j]


# ---------------------------------------------------------------- clock alignment

def align(D):
    """Offset function rank1 -> rank0 clock, its uncertainty (ns) and a summary."""
    A, B = D[0]["R"], D[1]["R"]
    pa = {e[2]: e for e in A["tpc_post"]}
    ca = {e[2]: e for e in A["tpc_recv_cqe"]}
    pb = {e[2]: e for e in B["tpc_post"]}
    cb = {e[2]: e for e in B["tpc_recv_cqe"]}
    seqs = sorted(set(pa) & set(ca) & set(pb) & set(cb), key=lambda s: pa[s][0])
    pts = [(pa[s][0], pa[s][0] - cb[s][1], ca[s][1] - pb[s][0]) for s in seqs]
    bursts, cur = [], []
    for p in pts:
        if cur and p[0] - cur[-1][0] > 100_000_000:
            bursts.append(cur)
            cur = []
        cur.append(p)
    if cur:
        bursts.append(cur)
    knots, half = [], 0
    for b in bursts:
        if len(b) < 10:  # a lone handshake (e.g. the first message after launch) is not a burst
            continue
        lo, hi = max(x[1] for x in b), min(x[2] for x in b)
        if lo > hi:
            raise ValueError("TpAllSum handshakes within one burst have no common offset")
        knots.append(((b[0][0] + b[-1][0]) / 2, (lo + hi) / 2, (hi - lo) / 2))
        half = max(half, (hi - lo) / 2)
    calls0 = sorted(A["jaccl_all_sum"] + A["jaccl_all_gather"])
    calls1 = sorted(B["jaccl_all_sum"] + B["jaccl_all_gather"])
    jb = []
    for x, y in zip(calls0, calls1):
        ps0 = [e[0] for e in within(A["jaccl_post_send"], x[0], x[1])]
        rc1 = [e[0] for e in within(B["jaccl_recv_cqe"], y[0], y[1])]
        ps1 = [e[0] for e in within(B["jaccl_post_send"], y[0], y[1])]
        rc0 = [e[0] for e in within(A["jaccl_recv_cqe"], x[0], x[1])]
        k, m = min(len(ps0), len(rc1)), min(len(ps1), len(rc0))
        if k and m:
            jb.append((x[0], max(ps0[i] - rc1[i] for i in range(k)), min(rc0[i] - ps1[i] for i in range(m))))
    if not knots:  # no decode handshakes: fall back to the JACCL bounds, per 1 s window
        win = defaultdict(lambda: [-(1 << 62), 1 << 62])
        for t, lo, hi in jb:
            w = win[t // 1_000_000_000]
            w[0], w[1] = max(w[0], lo), min(w[1], hi)
        knots = [(k * 1e9 + 5e8, (lo + hi) / 2, (hi - lo) / 2) for k, (lo, hi) in sorted(win.items())]
        half = max(k[2] for k in knots)
    xs = [k[0] for k in knots]

    def off(t0):
        if len(knots) == 1:
            return knots[0][1]
        i = min(max(bisect.bisect_left(xs, t0), 1), len(knots) - 1)
        (x0, y0, _), (x1, y1, _) = knots[i - 1], knots[i]
        return y0 + (y1 - y0) * (t0 - x0) / (x1 - x0)

    viol = max([max(0, lo - off(t), off(t) - hi) for t, lo, hi in jb] or [0])
    win = defaultdict(lambda: [-(1 << 62), 1 << 62])
    for t, lo, hi in jb:
        w = win[t // 1_000_000_000]
        w[0], w[1] = max(w[0], lo), min(w[1], hi)
    # Between bursts the interpolated offset can be off by as much as the JACCL bounds allow: the median 1 s
    # window's half-width is the conservative uncertainty used for the sensitivity runs.
    jwin = statistics.median((hi - lo) / 2 for lo, hi in win.values()) if win else 0
    widths = sorted(hi - lo for _, lo, hi in jb)
    drift = (knots[-1][1] - knots[0][1]) / (knots[-1][0] - knots[0][0]) * 1e6 if len(knots) > 1 else 0.0
    summary = dict(handshakes=len(pts), bursts=len(knots), burst_halfwidth_us=round(half / 1e3, 1),
                   jaccl_calls=len(jb), jaccl_width_us_min=round(widths[0] / 1e3, 1) if widths else None,
                   jaccl_width_us_median=round(statistics.median(widths) / 1e3, 1) if widths else None,
                   jaccl_violation_us=round(viol / 1e3, 1), drift_ppm=round(drift, 2),
                   uncertainty_at_bursts_us=round((half + viol) / 1e3, 1),
                   jaccl_1s_window_halfwidth_us_median=round(jwin / 1e3, 1),
                   uncertainty_us=round(max(half + viol, jwin) / 1e3, 1))
    return off, max(half + viol, jwin), summary


# ---------------------------------------------------------------- schedule and pair classes

def schedule(chunks, layers=LAYERS, lag=LAG):
    """pipeline.rs `schedule`: [(chunk, half, round)]."""
    order, active, done, nxt, rnd = [], [], [0] * chunks, 0, 0
    while active or nxt < chunks:
        if nxt < chunks and len(active) < ACTIVE and (not active or done[active[-1]] >= 2 * lag):
            active.append(nxt)
            nxt += 1
        for k in list(active):
            order.append((k, done[k], rnd))
            done[k] += 1
            if done[k] == 2 * layers:
                active.remove(k)
        rnd += 1
    return order


def slice_classes(rows):
    sizes = [CHUNK] * (rows // CHUNK) + ([rows % CHUNK] if rows % CHUNK else [])
    order = schedule(len(sizes))
    by_round = defaultdict(list)
    for k, h, rd in order:
        by_round[rd].append(k)
    out = []
    for k, h, rd in order:
        mates = [m for m in by_round[rd] if m != k]
        if len(sizes) == 1:
            cls = "tail slice"
        elif not mates:
            cls = "unpaired half"
        elif sizes[k] == CHUNK and sizes[mates[0]] == CHUNK:
            cls = "full pair"
        elif sizes[k] == CHUNK:
            cls = "short partner: 4096 side"
        else:
            cls = "short partner: short side"
        out.append(dict(chunk=k, half=h, moe=h % 2 == 1, cls=cls, rows=sizes[k]))
    return out


# ---------------------------------------------------------------- attribution

class Rank:
    """One rank's rows, indexed for the attribution."""

    def __init__(self, R):
        self.R = R
        self.passes = Cover([(e[0], e[1]) for e in R["gpu_compute_pass"] if e[0] > 0])
        # each pass start -> the latest CPU signal its command buffer's waits were released by (None: no wait)
        sig = defaultdict(list)
        for e in R.get("cpu_event_signal", []) + R.get("cpu_fence_set", []):
            sig[(e[2], e[3])].append(e[0])
        for v in sig.values():
            v.sort()
        rel = defaultdict(int)
        for e in R.get("gpu_event_wait", []) + R.get("gpu_fence_wait", []):
            v = sig.get((e[4], e[3]), [])
            i = bisect.bisect_left(v, e[0])  # the first signal after the wait was encoded, else the last before
            t = v[i] if i < len(v) else (v[-1] if v else None)
            if t is not None:
                rel[e[2]] = max(rel[e[2]], t)
        self.released = {}
        for e in R["gpu_compute_pass"]:
            if e[0] > 0 and e[2] in rel:
                self.released[e[0]] = rel[e[2]]
        commit = {e[2]: e[1] for e in R.get("gpu_commit", [])}
        # each pass start -> when its command buffer was committed (host)
        self.committed = {}
        for e in R["gpu_compute_pass"]:
            if e[0] > 0 and e[2] in commit:
                self.committed[e[0]] = min(self.committed.get(e[0], 1 << 62), commit[e[2]])
        self.calls = sorted([(e[0], e[1], "sum", e[3]) for e in R["jaccl_all_sum"]] +
                            [(e[0], e[1], "gather", e[3]) for e in R["jaccl_all_gather"]])
        self.engram = sorted([(e[0], e[1], "engram", 0) for e in R["engram_rows"]] +
                             [(e[0], e[1], "engram", 0) for e in R.get("engram_hash", [])])
        self.ops = sorted(self.calls + self.engram)
        self.op_starts = [t[0] for t in self.ops]
        self.waits = Cover([(e[0], e[1]) for e in R["cpu_fence_wait"] + R["cpu_event_wait"]])
        cbend = {e[2]: e[1] for e in R["gpu_command_buffer"] if e[0] > 0}
        upd = defaultdict(list)
        for e in R["gpu_fence_update"] + R["gpu_event_signal"]:
            upd[(e[4], e[3])].append((e[0], cbend.get(e[2])))
        self.upd = upd

    def state(self, t):
        """CPU-stream state at t: ('engram'|'sum'|'gather', op) or ('wait', None) or ('idle', None)."""
        i = bisect.bisect_right(self.op_starts, t) - 1
        if i >= 0 and self.ops[i][1] > t:
            return self.ops[i][2], self.ops[i]
        if self.waits.containing(t):
            return "wait", None
        return "idle", None

    def ready(self, op, prev_end):
        """When an op's GPU input was ready: its fence/event wait's return when it waited, else the GPU end of the
        buffer that set the value (an upper bound on ready), else the op start."""
        s = op[0]
        for name in ("cpu_fence_wait", "cpu_event_wait"):
            w = within(self.R[name], prev_end - 1000, s + 1000)
            if w:
                w = w[-1]
                if w[1] - w[0] > 5000:
                    return w[1]
                c = [x for x in self.upd.get((w[2], w[3]), []) if x[0] <= w[0] and x[1]]
                if c:
                    return min(c[-1][1], s)
        return s


def peer_cause(peer, t):
    st, _ = peer.state(t)
    return {"engram": "peer-late: peer Engram", "sum": "peer-late: earlier collective",
            "gather": "peer-late: earlier collective", "wait": "peer-late: peer GPU (input not ready)"}.get(
        st, "peer-late: peer host/other")


def segments_for_call(me, peer, call, pcall, to_peer, bw_floor):
    """[(a, b, label)] partitioning the call [s, e) on this rank; P, C."""
    s, e, kind, nbytes = call
    ps_ = to_peer(pcall[0], inverse=True)  # the peer's start on this rank's clock
    P = min(max(s, ps_), e)
    posts = within(me.R["jaccl_post_send"], s, e)
    cqes = within(me.R["jaccl_recv_cqe"], s, e)
    first = max(P, posts[0][0]) if posts else P
    C = max(first, min(e, cqes[-1][0])) if cqes else e
    segs = []
    # peer-late, by the peer's state (sampled per peer op boundary)
    if P > s:
        a1, b1 = to_peer(s), to_peer(P)  # the window on the peer's clock
        i = max(0, bisect.bisect_left(peer.op_starts, a1) - 1)
        edges = set()
        for t in peer.ops[i:bisect.bisect_right(peer.op_starts, b1)]:
            edges |= {t[0], t[1]}
        j = max(0, bisect.bisect_left(peer.waits.starts, a1) - 1)
        for w in peer.waits.iv[j:bisect.bisect_right(peer.waits.starts, b1)]:
            edges |= set(w)
        cuts = sorted({s, P} | {to_peer(x, inverse=True) for x in edges if a1 < x < b1})
        for a, b in zip(cuts, cuts[1:]):
            segs.append((a, b, peer_cause(peer, to_peer((a + b) / 2))))
    floor = nbytes / bw_floor
    if first > P:
        segs.append((P, first, "host head"))
    wf = min(C, first + floor)
    segs.append((first, wf, "wire floor"))
    segs.append((wf, C, "wire beyond floor"))
    segs.append((C, e, "host tail"))
    return [x for x in segs if x[1] > x[0]], P, C


def attribute(D, off, requests=None, bw_floor=17.8, bws=(17.8, 40.0)):
    bwf = bw_floor  # bytes per ns == GB/s
    ranks = {r: Rank(D[r]["R"]) for r in (0, 1)}
    t_any = D[0]["slices"][0]["start_ns"]
    base = off(t_any)
    calls = {r: ranks[r].calls for r in (0, 1)}
    if len(calls[0]) != len(calls[1]) or any(x[2:] != y[2:] for x, y in zip(calls[0], calls[1])):
        raise ValueError("the ranks' collectives do not match one to one")
    cidx = {r: {c: i for i, c in enumerate(calls[r])} for r in (0, 1)}
    out = dict(requests={}, sums=[], gathers=[])
    reqs = sorted({s["request_id"] for s in D[0]["slices"]})
    if requests:
        reqs = [q for q in reqs if q in requests]
    for q in reqs:
        res = {}
        for r in (0, 1):
            me, peer = ranks[r], ranks[1 - r]
            # off() takes rank 0's clock; rank 1's time t maps to t + off(t + base) (off drifts by ppm, so the
            # base offset suffices to evaluate it).
            if r == 0:
                to_peer = lambda t, inverse=False: (t + off(t + base)) if inverse else (t - off(t))
            else:
                to_peer = lambda t, inverse=False: (t - off(t)) if inverse else (t + off(t + base))
            # to_peer(t): this rank's time -> peer clock; inverse: peer time -> this rank's clock
            tot = defaultdict(float)
            queued = defaultdict(float)
            nb_total = 0
            slices = sorted((s for s in D[r]["slices"] if s["request_id"] == q), key=lambda s: s["start_ns"])
            c0 = 0.0
            for sl in slices:
                lo, hi, rows = sl["start_ns"], sl["end_ns"], sl["bytes"]
                nb = Cover(complement(me.passes.iv, lo, hi))
                nb_total += nb.measure(lo, hi)
                ops = [t for t in me.ops if lo <= t[0] < hi]
                sums = [t for t in ops if t[2] == "sum"]
                classes = slice_classes(rows)
                if len(sums) != len(classes):
                    raise ValueError(f"request {q} rank {r} slice {rows} rows: {len(sums)} sums, schedule "
                                     f"{len(classes)}")
                cls_of = {t: c for t, c in zip(sums, classes)}
                segs = []
                prev_end = lo
                prev_kind = None
                for i, t in enumerate(ops):
                    # stream idle before this op
                    if t[0] > prev_end:
                        segs += idle_segments(nb, prev_end, t[0], prev_kind, t[2], me)
                    if t[2] == "engram":
                        segs.append((t[0], t[1], "Engram row op"))
                        info = None
                    else:
                        pc = calls[1 - r][cidx[r][t]]
                        cs, P, C = segments_for_call(me, peer, t, pc, to_peer, bwf)
                        segs += cs
                        info = (P, C)
                    # queue flag: the next collective's input ready while this op runs
                    nxt = next((u for u in ops[i + 1:] if u[2] != "engram"), None)
                    if nxt is not None:
                        rd = me.ready(nxt, t[1])
                        if rd < t[1]:
                            for a, b, lab in segs[-6:]:
                                if b > rd and a >= t[0]:
                                    queued[lab] += nb.measure(max(a, rd), b)
                    if t[2] != "engram":
                        s, e, kind, nbytes = t
                        P, C = info
                        rec = dict(request=q, rank=r, kind=kind, bytes=nbytes, slice_rows=rows,
                                   dur_ms=(e - s) / 1e6, peer_late_ms=(P - s) / 1e6, transfer_ms=(C - P) / 1e6,
                                   tail_ms=(e - C) / 1e6, exposed_ms=nb.measure(s, e) / 1e6,
                                   transport_exposed_ms=nb.measure(P, e) / 1e6)
                        for bw in bws:
                            rec[f"proj_{bw:g}_ms"] = nb.measure(P, min(e, P + nbytes / bw)) / 1e6
                            rec[f"static_start_{bw:g}_ms"] = nb.measure(s, s + nbytes / bw) / 1e6
                            rec[f"static_end_{bw:g}_ms"] = nb.measure(e - nbytes / bw, e) / 1e6
                        if kind == "sum":
                            rec.update(cls_of[t])
                            c0 += rec["exposed_ms"]
                            out["sums"].append(rec)
                        else:
                            rd = me.ready(t, prev_end)
                            rec["queue_ms"] = max(0, t[0] - rd) / 1e6
                            rec["queue_nonbusy_ms"] = nb.measure(min(rd, t[0]), t[0]) / 1e6
                            out["gathers"].append(rec)
                    prev_end, prev_kind = max(prev_end, t[1]), t[2]
                if hi > prev_end:
                    segs += idle_segments(nb, prev_end, hi, prev_kind, None, me)
                # attribute
                covered = 0
                per = defaultdict(float)
                for a, b, lab in segs:
                    a, b = max(a, lo), min(b, hi)
                    m = nb.measure(a, b)
                    tot[lab] += m
                    per[lab] += m
                    covered += m
                    if lab == "GPU late after release" and m > 1_000_000:
                        out.setdefault("long_signals", []).append(dict(request=q, rank=r, at_ms=(a - lo) / 1e6,
                                                                       ms=m / 1e6, slice_rows=rows))
                out.setdefault("slices", []).append(dict(request=q, rank=r, rows=rows, ctx=sl["aux"],
                                                         ms=(hi - lo) / 1e6, nonbusy_ms=nb.measure(lo, hi) / 1e6,
                                                         labels={k: v / 1e6 for k, v in per.items()}))
                check_partition(segs, lo, hi)
                if abs(covered - nb.measure(lo, hi)) > 1:
                    raise AssertionError(f"request {q} rank {r}: labelled {covered} ns != non-busy "
                                         f"{nb.measure(lo, hi)} ns")
            span = sum(s["end_ns"] - s["start_ns"] for s in slices)
            res[r] = dict(prefill_ms=span / 1e6, nonbusy_ms=nb_total / 1e6, c0_ms=c0,
                          labels={k: v / 1e6 for k, v in tot.items()},
                          queued={k: v / 1e6 for k, v in queued.items()},
                          c1_ms=sum(tot[k] for k in TP_LABELS) / 1e6,
                          skew_ms=sum(tot[k] for k in SKEW_LABELS) / 1e6,
                          rows=sum(s["bytes"] for s in slices))
        # critical rank: the one its peer waits for longer (more skew on the other rank)
        crit = 0 if res[1]["skew_ms"] >= res[0]["skew_ms"] else 1
        out["requests"][q] = dict(ranks=res, critical=crit)
    return out


def idle_segments(nb, a, b, prev_kind, next_kind, me):
    """Stream idle [a, b) after an op of prev_kind (ending at a), before one of next_kind (None: the slice end).
    When the GPU resumes inside [a, b) and the buffer that resumes was released by a CPU signal at or after a (the
    previous op's output), the idle run up to then is that op's signal latency. Otherwise the GPU waited for
    something else (the host's commit, another stream): other. When the GPU is still idle as the next op starts,
    it waits for that op: Engram if it is a row op, else other."""
    iv = nb.containing(a)
    if prev_kind and iv and iv[1] <= b:
        rel = me.released.get(iv[1])
        if rel is None or rel < a - 50_000 or me.committed.get(iv[1], 0) > a:
            return [(a, b, "other (stream idle)")]
        lab = "signal after row op" if prev_kind == "engram" else "signal after collective"
        m = min(iv[1], a + SIGNAL_MAX)  # beyond it the GPU had its input and still did not run: not a signal
        return [(a, m, lab), (m, iv[1], "GPU late after release"), (iv[1], b, "other (stream idle)")]
    if iv and next_kind == "engram":
        return [(a, b, "stream idle before row op")]
    return [(a, b, "other (stream idle)")]


def check_partition(segs, lo, hi):
    """No ms is labelled twice: the segments are disjoint."""
    iv = sorted((max(a, lo), min(b, hi)) for a, b, _ in segs if min(b, hi) > max(a, lo))
    for (a0, b0), (a1, b1) in zip(iv, iv[1:]):
        if a1 < b0 - 1:
            raise AssertionError(f"segments overlap: [{a0}, {b0}) and [{a1}, {b1})")


# ---------------------------------------------------------------- report

def fmt(x, nd=1):
    return "-" if x is None else f"{x:,.{nd}f}"


def report(run, res, align_summary, unc_ns, res_lo=None, res_hi=None):
    L = [f"# TP overlap attribution: {os.path.basename(run.rstrip('/'))}", ""]
    L += ["## Clock alignment (rank 1 -> rank 0)", "", "| " + " | ".join(align_summary) + " |",
          "|" + "---|" * len(align_summary), "| " + " | ".join(str(v) for v in align_summary.values()) + " |", ""]
    L += ["## Per request and rank: non-busy ms by cause", "",
          "C0 = Σ per sum of (call − compute-pass overlap); C1 = TP transport labels; skew = peer-late not caused "
          "by a collective. Critical rank = the rank its peer waits on longer.", ""]
    hdr = ["req", "rows", "rank", "crit", "prefill", "non-busy", "C0", "C1"] + [l for l in LABELS]
    L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for q, d in res["requests"].items():
        for r in (0, 1):
            x = d["ranks"][r]
            L.append("| " + " | ".join([str(q), f"{x['rows']:,}", str(r), "*" if d["critical"] == r else "",
                                         fmt(x["prefill_ms"], 0), fmt(x["nonbusy_ms"]), fmt(x["c0_ms"]),
                                         fmt(x["c1_ms"])] + [fmt(x["labels"].get(l, 0)) for l in LABELS]) + " |")
    L.append("")
    if res_lo and res_hi:
        L += [f"C1 on the critical rank with the offset at −/+ its uncertainty (±{unc_ns / 1e3:.1f} µs):", ""]
        for q, d in res["requests"].items():
            r = d["critical"]
            L.append(f"- request {q}: {fmt(res_lo['requests'][q]['ranks'][r]['c1_ms'])} … "
                     f"{fmt(res_hi['requests'][q]['ranks'][r]['c1_ms'])} ms (mid {fmt(d['ranks'][r]['c1_ms'])})")
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- self-test

def self_test():
    ms = 1_000_000

    shift = [0]  # rank 0's clock minus rank 1's, for the case being built

    def T(x):
        return int(round((x + 1) * ms)) + shift[0]

    def rank(passes, sums, posts=(), cqes=(), waits=(), engram=(), upd=(), cbs=(), tpc=(), clock=0, rel=()):
        shift[0] = clock
        R = {k: [] for k in KEEP}
        R["gpu_compute_pass"] = [(T(a), T(b), i + 1, 1, 4) for i, (a, b) in enumerate(passes)]
        # rel: (pass index, time of the CPU signal that released its buffer)
        R["gpu_event_wait"] = [(T(t) - ms, T(t) - ms, i + 1, 1, 100 + i) for i, t in rel]
        R["cpu_event_signal"] = [(T(t), T(t), 100 + i, 1, 0) for i, t in rel]
        R["jaccl_all_sum"] = [(T(a), T(b), i + 1, n, 2) for i, (a, b, n) in enumerate(sums)]
        R["jaccl_post_send"] = [(T(a), T(a) + 1000, 0x10000, 524288, 0) for a in posts]
        R["jaccl_recv_cqe"] = [(T(a), T(a), 0x20001, 524288, 0) for a in cqes]
        R["cpu_fence_wait"] = [(T(a), T(b), k, v, 0) for a, b, k, v in waits]
        R["engram_rows"] = [(T(a), T(b), 1, 1, 0) for a, b in engram]
        R["gpu_fence_update"] = [(T(a), T(a), cb, v, k) for a, cb, v, k in upd]
        R["gpu_command_buffer"] = [(T(a), T(b), cb, 0, 4) for a, b, cb in cbs]
        R["tpc_post"] = [(T(a), T(a) + 1000, s, 64, 0) for s, a, _ in tpc]
        R["tpc_recv_cqe"] = [(T(c), T(c), s, 64, 0) for s, _, c in tpc]
        shift[0] = 0
        for v in R.values():
            v.sort()
        return R

    def run(R0, R1, rows=CHUNK, clock=0):
        sl = [dict(name="serve_prefill_slice", start_ns=T(0), end_ns=T(20), bytes=rows, aux=0, request_id=1)]
        sl0 = [dict(sl[0], start_ns=sl[0]["start_ns"] + clock, end_ns=sl[0]["end_ns"] + clock)]
        D = {0: dict(R=R0, slices=sl0), 1: dict(R=R1, slices=sl)}
        off, unc, summ = align(D)
        assert summ["bursts"] == 1, summ  # the handshake path, not the JACCL fallback
        return attribute(D, off, bw_floor=17.8)

    # One TpAllSum burst of 12 handshakes (bursts shorter than 10 are dropped), 1 us each way on both ranks' clocks:
    # the offset is the clock shift of the case, +/- 1 us.
    tpc = [(k, 0.5 + 0.01 * k, 0.501 + 0.01 * k) for k in range(1, 13)]
    n = 41943040
    floor = n / 17.8 / ms
    # The schedule check needs 80 sums per one-chunk slice; pad with 79 hidden tiny sums after the case's sum(s).
    def pad(k):
        return [(17 + i * 0.01, 17 + i * 0.01 + 0.005, 2508800) for i in range(80 - k)]

    def cqes_for(k):
        return [17 + i * 0.01 + 0.004 for i in range(80 - k)]

    # 1. fully hidden: GPU busy throughout
    s = [(10, 13, n)] + pad(1)
    R0 = rank([(0, 20)], s, posts=[10.02] + [x[0] + 0.001 for x in s[1:]], cqes=[12.98] + cqes_for(1), tpc=tpc)
    R1 = rank([(0, 20)], s, posts=[10.02] + [x[0] + 0.001 for x in s[1:]], cqes=[12.98] + cqes_for(1), tpc=tpc)
    out = run(R0, R1, rows=245)
    x = out["requests"][1]["ranks"][0]
    assert x["nonbusy_ms"] == 0 and x["c1_ms"] == 0 and x["c0_ms"] == 0, x
    # 2. peer late: rank 1's GPU busy until 12 (fence wait 9.5-12), rank 0 enters at 10, idle 10-14.1
    s0 = [(10, 14, n)] + pad(1)
    s1 = [(12, 14, n)] + pad(1)
    R0 = rank([(0, 10), (14.1, 20)], s0, posts=[10.02] + [x[0] + 0.001 for x in s0[1:]],
              cqes=[13.98] + cqes_for(1), tpc=tpc, rel=[(1, 14.0)])
    R1 = rank([(0, 12), (14.1, 20)], s1, posts=[12.02] + [x[0] + 0.001 for x in s1[1:]],
              cqes=[13.98] + cqes_for(1), waits=[(9.5, 12, 7, 1)], tpc=tpc, rel=[(1, 14.0)])
    out = run(R0, R1, rows=245)
    x = out["requests"][1]["ranks"][0]["labels"]
    assert abs(x["peer-late: peer GPU (input not ready)"] - 2.0) < 1e-3, x
    assert x.get("host head", 0) < 1e-6 and abs(x["wire floor"] - min(floor, 1.98)) < 1e-3, x  # posts precede P
    assert abs(x["host tail"] - 0.02) < 1e-3 and abs(x["signal after collective"] - 0.1) < 1e-3, x
    assert abs(sum(x.values()) - 4.1) < 1e-3, x
    assert out["requests"][1]["critical"] == 1  # rank 0 waits for rank 1: rank 1 is critical
    y = out["requests"][1]["ranks"][1]["labels"]
    assert not any(k.startswith("peer-late") for k in y), y
    # 2b. the same with rank 0's clock 7e11 ns ahead of rank 1's (the offset must be applied both ways)
    big = 700_000_000_000
    R0 = rank([(0, 10), (14.1, 20)], s0, posts=[10.02] + [x[0] + 0.001 for x in s0[1:]],
              cqes=[13.98] + cqes_for(1), tpc=tpc, clock=big, rel=[(1, 14.0)])
    R1 = rank([(0, 12), (14.1, 20)], s1, posts=[12.02] + [x[0] + 0.001 for x in s1[1:]],
              cqes=[13.98] + cqes_for(1), waits=[(9.5, 12, 7, 1)], tpc=tpc, rel=[(1, 14.0)])
    out2 = run(R0, R1, rows=245, clock=big)
    for r in (0, 1):
        a, b = out["requests"][1]["ranks"][r]["labels"], out2["requests"][1]["ranks"][r]["labels"]
        assert all(abs(a.get(k, 0) - b.get(k, 0)) < 1e-3 for k in set(a) | set(b)), (r, a, b)
    # 2c. mirrored, with the clock shift: rank 0's GPU busy until 12, rank 1 enters at 10 and waits for rank 0
    R0 = rank([(0, 12), (14.1, 20)], s1, posts=[12.02] + [x[0] + 0.001 for x in s1[1:]],
              cqes=[13.98] + cqes_for(1), waits=[(9.5, 12, 7, 1)], tpc=tpc, clock=big, rel=[(1, 14.0)])
    R1 = rank([(0, 10), (14.1, 20)], s0, posts=[10.02] + [x[0] + 0.001 for x in s0[1:]],
              cqes=[13.98] + cqes_for(1), tpc=tpc, rel=[(1, 14.0)])
    out3 = run(R0, R1, rows=245, clock=big)
    assert out3["requests"][1]["critical"] == 0, out3["requests"][1]["critical"]
    for r in (0, 1):
        a, b = out["requests"][1]["ranks"][1 - r]["labels"], out3["requests"][1]["ranks"][r]["labels"]
        assert all(abs(a.get(k, 0) - b.get(k, 0)) < 1e-3 for k in set(a) | set(b)), (r, a, b)
    # 3. queued: sum 2's input ready at 11 (its buffer ended at 11) while sum 1 runs 10-13; GPU idle 11-16.1
    s = [(10, 13, n), (13, 16, n)] + pad(2)
    common = dict(posts=[10.02, 13.02] + [x[0] + 0.001 for x in s[2:]], cqes=[12.98, 15.98] + cqes_for(2),
                  waits=[(13.0, 13.001, 9, 2)], upd=[(9.0, 5, 2, 9)], cbs=[(9.0, 11.0, 5)], tpc=tpc,
                  rel=[(1, 16.0)])
    R0 = rank([(0, 11), (16.1, 20)], s, **common)
    R1 = rank([(0, 11), (16.1, 20)], s, **common)
    out = run(R0, R1, rows=245)
    x = out["requests"][1]["ranks"][0]
    assert abs(sum(x["labels"].values()) - 5.1) < 1e-3 and abs(x["nonbusy_ms"] - 5.1) < 1e-3, x
    assert abs(sum(x["queued"].values()) - 2.0) < 1e-3, x  # 11-13: sum 2 queued behind sum 1
    assert abs(x["c1_ms"] - 5.1) < 1e-3, x
    # 3b. the GPU resumes 5 ms after a hidden-input sum without a release by it: other, not signal latency
    s = [(10, 13, n)] + pad(1)
    R0 = rank([(0, 13), (18, 20)], s, posts=[10.02] + [x[0] + 0.001 for x in s[1:]], cqes=[12.98] + cqes_for(1),
              tpc=tpc)
    out = run(R0, R0, rows=245)
    x = out["requests"][1]["ranks"][0]["labels"]
    assert x["other (stream idle)"] >= 4.0 - 1e-3 and x.get("signal after collective", 0) < 1e-6, x
    # 4. overlap guard: overlapping segments are rejected
    try:
        check_partition([(0, 5000, "a"), (4000, 6000, "b")], 0, 10000)
    except AssertionError:
        pass
    else:
        raise AssertionError("overlapping segments accepted")
    # 5. schedule: 4 chunks give 320 halves, 2 + 2 unpaired; 4096 + 533 pairs every round but 4
    c = slice_classes(16384)
    assert len(c) == 320 and sum(x["cls"] == "unpaired half" for x in c) == 4
    c = slice_classes(4629)
    assert {x["cls"] for x in c} == {"unpaired half", "short partner: 4096 side", "short partner: short side"}
    assert sum(x["cls"] == "unpaired half" for x in c) == 4 and c[0]["rows"] == 4096
    # 6. capture completeness: a finalized capture with pass timestamps and nothing dropped is complete; each hole
    #    is reported
    def capture(**extra):
        R = {k: [] for k in KEEP}
        R["timeline_start"] = [(1, 1, 1, 4_000_000, 65536)]
        R["timeline_pass_start"] = [(2, 2, 1, 2048, 0)]
        R["timeline_pass_end"] = [(9, 9, 100, 0, 0)]
        R["timeline_end"] = [(10, 10, 1, 500, 0)]
        R.update(extra)
        return {0: dict(R=R, slices=[]), 1: dict(R={k: list(v) for k, v in R.items()}, slices=[])}
    assert completeness(capture()) == []
    for extra in (dict(timeline_overflow=[(3, 4, 0, 65536, 7)]), dict(timeline_limit=[(5, 5, 0, 4_000_000, 0)]),
                  dict(timeline_pass_drop=[(3, 4, 0, 2048, 2)]), dict(timeline_pass_invalid=[(3, 3, 0, 0, 1)]),
                  dict(timeline_pass_start=[(2, 2, 0, 0, 1)]), dict(timeline_pass_end=[(9, 9, 100, 2, 0)]),
                  dict(timeline_end=[]), dict(timeline_end=[(10, 10, 1, 500, 3)])):
        assert len(completeness(capture(**extra))) == 2, extra  # both ranks
    print("self-test ok")


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", nargs="?")
    p.add_argument("--requests", help="comma-separated request ids (default: all with prefill slices)")
    p.add_argument("--bw-floor", type=float, default=17.8, help="wire floor, GB/s (default 17.8)")
    p.add_argument("--bw", type=float, action="append", help="projection bandwidths, GB/s (default 17.8, 40)")
    p.add_argument("--json", help="write per-request and per-sum results here")
    p.add_argument("--md", help="write the markdown report here (default stdout)")
    p.add_argument("--cache", help="directory for a parsed-row cache")
    p.add_argument("--allow-incomplete", action="store_true",
                   help="report a capture with holes anyway (warned on stderr and in the report)")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        return self_test()
    if not a.run:
        p.error("RUN_DIR required")
    D = load(a.run, a.cache)
    holes = completeness(D)
    if holes and not a.allow_incomplete:
        p.exit(1, "prefill-overlap-report: incomplete capture, refused (--allow-incomplete reports anyway):\n  "
               + "\n  ".join(holes) + "\n")
    for h in holes:
        print(f"WARNING: incomplete capture: {h}", file=sys.stderr)
    off, unc, summ = align(D)
    reqs = [int(x) for x in a.requests.split(",")] if a.requests else None
    bws = tuple(a.bw or (17.8, 40.0))
    res = attribute(D, off, reqs, a.bw_floor, bws)
    res_lo = attribute(D, lambda t: off(t) - unc, reqs, a.bw_floor, bws)
    res_hi = attribute(D, lambda t: off(t) + unc, reqs, a.bw_floor, bws)
    md = report(a.run, res, summ, unc, res_lo, res_hi)
    if holes:
        md = "\n".join(["**WARNING: incomplete capture; missing passes count as GPU idle.**", ""]
                        + [f"- {h}" for h in holes] + ["", md])
    if a.json:
        json.dump(dict(run=a.run, align=summ, result=res, incomplete=holes,
                       c1_lo={q: {r: v["ranks"][r]["c1_ms"] for r in (0, 1)} for q, v in res_lo["requests"].items()},
                       c1_hi={q: {r: v["ranks"][r]["c1_ms"] for r in (0, 1)} for q, v in res_hi["requests"].items()}),
                  open(a.json, "w"), indent=1)
    if a.md:
        open(a.md, "w").write(md + "\n")
    else:
        print(md)


if __name__ == "__main__":
    main()
