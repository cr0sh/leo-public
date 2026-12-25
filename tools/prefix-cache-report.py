#!/usr/bin/env python3
"""The report of a prefix-cache sweep (tools/prefix-cache-sweep.sh): reads the session dir and prints a table per case
(equal to its cold reference, cached_tokens against the expected hit, the tier, TTFT miss vs hit, both ranks'
prefix.jsonl agreeing), the corrupt-block vote, the capture overhead, SSD write ms per block, the stop flush, and
decode p50 with and without SSD writes in flight; writes it to <session>/summary.md and exits 1 when a gate fails
(informational gates, listed as INFO when not met, never fail it). <data> is Leo's data dir,
${XDG_DATA_HOME:-~/.local/share}/leo (crates/leo-paths).

  tools/prefix-cache-report.py SESSION_DIR the report
  tools/prefix-cache-report.py blocks      one JSON line per block file under <data>/prefix-cache (path, size)
  tools/prefix-cache-report.py watch SECONDS NAME
                                         polls the block files every 10 ms until <data>/NAME.stop exists (then
                                         deletes that file and exits) or SECONDS pass: one JSON line per file as it
                                         appears (path, seen_ms: unix ms; the files there at the start have initial:
                                         true). A block file appears by its rename once written, so seen_ms is the
                                         write's end (within 10 ms), whatever its mtime. NAME: [A-Za-z0-9_-]+. The sweep
                                         stops it by creating the stop file, never by a kill.
  tools/prefix-cache-report.py corrupt INDEX PATH...  of the block files PATH, the one whose header says block INDEX (it
                                         must be exactly one): flips one payload byte (the header stays valid, so
                                         the start index keeps it and the load's checksum rejects it); prints it
  tools/prefix-cache-report.py ensure-corrupt INDEX PATH...  the same file: says so when its checksum still fails, else
                                         corrupts it again (the sweep's --resume-on2)
  tools/prefix-cache-report.py clock       this Mac's unix ms (the sweep's clock offset of the other host)
The sweep runs blocks, watch and clock on the other host (rank 0) too (`ssh <alias> python3 - <args> < this`).

Session dir inputs (written by the sweep): client.jsonl (crates/leo-rank/tests/prefix_e2e.rs), runs.txt
(`<phase>=<run dir>`, `ready_<phase>=<s>`), clock.txt (`hi_offset_ms=<the other host minus the lock host>`),
watch-wy-rank{0,1}.jsonl, corrupt.txt, stats-<phase>-rank{0,1}.json; per run dir rank{0,1}/{prefix.jsonl,log}.
"""
import glob
import hashlib
import json
import os
import re
import statistics
import struct
import sys
import time

_XDG_DATA = os.environ.get("XDG_DATA_HOME", "")
DATA = os.path.join(_XDG_DATA if os.path.isabs(_XDG_DATA) else os.path.expanduser("~/.local/share"), "leo")

BLOCK = 4096
# SWA Bounded Replay allows hits up to floor(ctx / BLOCK) blocks (including full-context hits).
PHASES = ["off", "on1", "on2"]
REF = {"Y": "Y0"}  # Y (decoded behind W's insert) is Y0's request
# Fields both ranks' prefix.jsonl lines must share; the corrupt case (CORRUPT) differs in loaded, from_* and
# inserted by design (the damaged rank loads fewer blocks, then captures the rejected one again).
AGREE = ["ctx", "planned", "agreed"]
SAME = ["loaded", "from_memory", "from_ssd", "inserted", "bytes"]
# The corrupt-block case: in this phase, case C's chain is cut at this block on CORRUPT_RANK (tools/prefix-cache-sweep.sh)
CORRUPT = ("on2", "C", 1)
CORRUPT_RANK = 1
# The block file header (leo-rank prefix/store.rs Header::encode): magic, format, 3 shas, rank, size, block size,
# block index, key, parent_state_id, payload length.
MAGIC = b"LEOPFXB\0"
INDEX_AT = 8 + 4 + 3 * 32 + 3 * 4
HEADER_LEN = INDEX_AT + 4 + 2 * 32 + 8


def jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def kv(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            m = re.match(r"^([\w.-]+)=(.*)$", line.strip())
            if m:
                out[m.group(1)] = m.group(2)
    return out


def ms(x):
    return "-" if x is None else f"{x:,.0f}"


def p50(xs):
    return statistics.median(xs) if xs else None


def per_token(events):
    """(start ms, end ms, per-token ms) of each later event's gap, relative to the send."""
    out = []
    for (t0, _), (t1, n) in zip(events, events[1:]):
        out.extend([(t0, t1, (t1 - t0) / n)] * n)
    return out


class Report:
    def __init__(self, d):
        self.d = d
        self.lines = []
        self.gates = []  # (name, ok, detail, informational)
        self.recs = jsonl(f"{d}/client.jsonl")
        self.runs = kv(f"{d}/runs.txt")
        self.clock = kv(f"{d}/clock.txt")

    def out(self, s=""):
        self.lines.append(s)

    def gate(self, name, ok, detail="", info=False):
        """A gate; an informational one is listed (INFO when not ok) but never fails the report."""
        self.gates.append((name, ok, detail, info))

    def table(self, head, rows):
        self.out("| " + " | ".join(head) + " |")
        self.out("|" + "---|" * len(head))
        for r in rows:
            self.out("| " + " | ".join(str(c) for c in r) + " |")
        self.out()

    # ------------------------------------------------------------------ inputs

    def prefix(self, phase, rank):
        run = self.runs.get(phase)
        return sorted(jsonl(f"{run}/rank{rank}/prefix.jsonl"), key=lambda r: r["id"]) if run else []

    def phase_recs(self, phase):
        return sorted([r for r in self.recs if r.get("phase") == phase], key=lambda r: r.get("sent_ms", 0))

    def ref(self, case):
        c = REF.get(case, case)
        rs = [r for r in self.recs if r.get("phase") == "off" and r.get("case") == c and not r.get("error")]
        return rs[-1] if rs else None

    # ------------------------------------------------------------------ the cases

    def cases(self):
        mem, ssd = set(), set()
        rows = []
        for phase in PHASES:
            recs = self.phase_recs(phase)
            if not recs:
                continue
            mem = set()  # a launch starts with an empty memory tier
            p = {r: self.prefix(phase, r) for r in (0, 1)}
            if phase != "off":
                ok = all(len(p[r]) == len(recs) for r in (0, 1))
                self.gate(f"{phase}: one prefix.jsonl line per request on both ranks", ok,
                          f"requests {len(recs)}, rank0 {len(p[0])}, rank1 {len(p[1])}")
                bad = [(a["id"], k, a.get(k), b.get(k)) for a, b in zip(p[0], p[1]) for k in AGREE
                       if a.get(k) != b.get(k) or a["id"] != b["id"]]
                self.gate(f"{phase}: both ranks' prefix.jsonl agree ({', '.join(AGREE)})", not bad,
                          "; ".join(f"id {i} {k}: {x} vs {y}" for i, k, x, y in bad[:6]))
                bad = [(a["id"], k, a.get(k), b.get(k)) for (a, b), q in zip(zip(p[0], p[1]), recs) for k in SAME
                       if a.get(k) != b.get(k) and (phase, q["case"]) != CORRUPT[:2]]
                self.gate(f"{phase}: both ranks' prefix.jsonl agree ({', '.join(SAME)}; the corrupt case excepted)",
                          not bad, "; ".join(f"id {i} {k}: {x} vs {y}" for i, k, x, y in bad[:6]))
            for i, r in enumerate(recs):
                case = r["case"]
                if r.get("error"):
                    rows.append([phase, case, "ERROR", r["error"][:80]] + [""] * 8)
                    self.gate(f"{phase} {case}: served", False, r["error"][:200])
                    continue
                keys = r.get("blocks", [])
                ctx = r["prompt_len"] - 1
                cached = (r.get("usage") or {}).get("prompt_tokens_details", {}).get("cached_tokens")
                exp, exp_tier = 0, "-"
                if phase != "off":
                    cap = ctx // BLOCK
                    n = 0
                    while n < min(cap, len(keys)) and (keys[n] in mem or keys[n] in ssd):
                        n += 1
                    if (phase, case) == CORRUPT[:2]:
                        n = min(n, CORRUPT[2])  # the damaged rank loads up to its corrupt block; the vote's min
                    exp = n * BLOCK
                    if n:
                        exp_tier = "memory" if all(k in mem for k in keys[:n]) else "ssd"
                    mem.update(keys)
                    ssd.update(keys)
                pr = p[0][i] if phase != "off" and i < len(p[0]) else None
                tier = "-"
                if pr:
                    tier = "/".join(t for t, c in (("memory", pr["from_memory"]), ("ssd", pr["from_ssd"])) if c) or "-"
                    if pr["ctx"] != ctx or pr["agreed"] != (cached or 0):
                        self.gate(f"{phase} {case}: prefix.jsonl matches the request", False,
                                  f"line id {pr['id']}: ctx {pr['ctx']} vs {ctx}, agreed {pr['agreed']} vs cached {cached}")
                ref = self.ref(case) if phase != "off" else None
                eq = "-"
                if ref is not None:
                    same = ref["tokens"] == r["tokens"] and ref["text"] == r["text"]
                    eq = "yes" if same else f"NO (first diff at {first_diff(ref['tokens'], r['tokens'])})"
                    self.gate(f"{phase} {case}: equals the cold reference (tokens, logprob bits)", same, eq,
                              info=(cached or 0) > 0)
                elif phase != "off" and case != "W":
                    self.gate(f"{phase} {case}: has a cold reference", False, "no off record")
                if phase != "off":
                    self.gate(f"{phase} {case}: cached_tokens = expected hit", cached == exp,
                              f"cached {cached}, expected {exp}")
                    if exp and exp_tier == "ssd" and pr:
                        self.gate(f"{phase} {case}: hit loaded from SSD", pr["from_ssd"] > 0, f"tier {tier}")
                if r.get("warning"):
                    self.gate(f"{phase} {case}: prompt token count", False, r["warning"])
                rows.append([
                    phase, case, r["prompt_len"], eq, cached, exp, tier,
                    ms(ref["ttft_ms"]) if ref else "-", ms(r["ttft_ms"]),
                    len(r["tokens"]), r.get("finish"),
                    f"{pr['restore_ms']:.0f}/{pr['inserted']}/{pr['insert_ms']:.0f}" if pr else "-",
                ])
        self.out("## Cases")
        self.out("Equal = tokens and logprob f32 bits equal the serve-off (cold) record of the case (informational on "
                 "hits under SWA Bounded Replay). Expected = the leading cached blocks of the prefilled context "
                 "(no eviction assumed). Tier, restore/inserted/insert ms: rank 0's prefix.jsonl.")
        self.out()
        self.table(["phase", "case", "prompt", "equal", "cached", "expected", "tier", "TTFT cold ms", "TTFT ms",
                    "tokens", "finish", "restore ms/ins/ins ms"], rows)

    def overhead(self):
        # P1 is the first request of serve-off (a cold launch's first prefill runs slow), so P1-on (a miss that
        # captures) is held against the median of serve-off's later misses P2-P4 (the same 16,584-token shape).
        off = [self.ref(c) for c in ("P2", "P3", "P4")]
        off = [r["ttft_ms"] for r in off if r]
        on = [r for r in self.phase_recs("on1") if r["case"] == "P1" and not r.get("error")]
        self.out("## Capture overhead (P1-on, a miss that captures, vs the median of serve-off's misses P2-P4)")
        if off and on:
            base = p50(off)
            d = on[0]["ttft_ms"] / base - 1
            self.out(f"TTFT serve-off P2-P4 {', '.join(ms(t) for t in off)} ms (median {ms(base)}), serve-on P1 "
                     f"{ms(on[0]['ttft_ms'])} ms: {d:+.2%} (one capturing run; informational, the plan's target is 2 %)")
            self.gate("capture overhead: P1-on TTFT within 2 % of serve-off's median miss", d <= 0.02, f"{d:+.2%}",
                      info=True)
        else:
            self.out("missing P1 / P2-P4 records")
        self.out()

    # ------------------------------------------------------------------ SSD, stop flush, status

    def ssd(self):
        self.out("## SSD tier and the stop flush")
        rows = []
        for phase in ["on1", "on2"]:
            for r in (0, 1):
                s = load_json(f"{self.d}/stats-{phase}-rank{r}.json")
                if not s:
                    rows.append([phase, r, "no stats.json"] + [""] * 6)
                    continue
                per = s["write_ms"] / s["writes"] if s["writes"] else None
                rows.append([phase, r, s["memory"]["blocks"], s["ssd"]["blocks"], s["ssd"]["bytes"], s["writes"],
                             f"{per:.2f}" if per is not None else "-", s["pending"], s["write_skips"]])
                if phase == "on1":
                    self.gate(f"stop after on1: rank {r} stats.json shows SSD blocks, none pending",
                              s["ssd"]["blocks"] > 0 and s["pending"] == 0,
                              f"ssd blocks {s['ssd']['blocks']}, pending {s['pending']}")
        self.out("stats.json after each stop (writes and ms are the launch's):")
        self.out()
        self.table(["after", "rank", "mem blocks", "ssd blocks", "ssd bytes", "writes", "ms/block", "pending",
                    "skips"], rows)
        for phase in ["on1", "on2"]:
            run = self.runs.get(phase)
            for r in (0, 1):
                log = f"{run}/rank{r}/log" if run else None
                if not log or not os.path.exists(log):
                    self.out(f"- {phase} rank {r}: no log")
                    continue
                text = strip(open(log, errors="replace").read())
                fl = [l for l in text.splitlines() if "prefix cache flushed" in l or "flush hit its deadline" in l]
                self.out(f"- {phase} rank {r} flush: " + (fl[-1].strip()[-160:] if fl else "NO flush line"))
                if phase == "on1":
                    self.gate(f"on1 rank {r}: the stop flushed", any("prefix cache flushed" in l for l in fl),
                              fl[-1].strip()[-120:] if fl else "no flush line")
        self.out()

    def health(self):
        self.out("## Launches")
        rows = []
        for phase in PHASES:
            run = self.runs.get(phase)
            hits = []
            for r in (0, 1):
                log = f"{run}/rank{r}/log" if run else None
                if log and os.path.exists(log):
                    for l in strip(open(log, errors="replace").read()).splitlines():
                        expected = (phase, r) == (CORRUPT[0], CORRUPT_RANK) and "rejecting" in l
                        if not expected and (re.search(r"\b(ERROR|error:|panic|abort)", l) or "rejecting" in l
                                             or "prefix block rejected" in l or "flush hit its deadline" in l):
                            hits.append(f"rank{r}: {l.strip()[:200]}")
            rows.append([phase, run or "-", self.runs.get(f"ready_{phase}", "-"), len(hits)])
            if run:
                self.gate(f"{phase}: no errors in the rank logs", not hits, "; ".join(hits[:3]))
        self.table(["phase", "run dir", "launch → ready s", "log hits"], rows)

    # ------------------------------------------------------------------ decode under SSD writes

    def decode(self):
        self.out("## Decode with SSD writes in flight")
        on1 = self.phase_recs("on1")
        w = next((r for r in on1 if r["case"] == "W"), None)
        y = next((r for r in on1 if r["case"] == "Y"), None)
        y0 = next((r for r in on1 if r["case"] == "Y0"), None)
        y0off = self.ref("Y0")
        if not (w and y and y0) or any(r.get("error") for r in (w, y, y0)):
            self.out("missing or failed W / Y / Y0 records")
            self.gate("decode under writes measured", False, "missing records")
            self.out()
            return
        p0 = self.prefix("on1", 0)
        p1 = self.prefix("on1", 1)
        idx = {id(r): i for i, r in enumerate(on1)}

        def line(p, r):
            i = idx[id(r)]
            return p[i] if i < len(p) else None

        rows = []
        for rank, p in ((0, p0), (1, p1)):
            lw, ly, ly0 = line(p, w), line(p, y), line(p, y0)
            if not (lw and ly and ly0):
                continue
            rows.append([rank, ly0["pending"], lw["inserted"], lw["pending"], ly["ssd_writes"] - lw["ssd_writes"],
                         ly["pending"], f"{(lw['ssd_write_ms'] / lw['ssd_writes']) if lw['ssd_writes'] else 0:.2f}"])
        self.out("prefix.jsonl (each line is written after the request's insert): Y0's pending (should be 0: the "
                 "baseline decodes with no write queued); W's inserted blocks and pending right after its insert; the "
                 "SSD writes completed between W's insert and Y's end (Y's ssd_writes − W's); Y's pending at its end. "
                 "Whether those writes met Y's decode comes from the block files' appearance below.")
        self.out()
        self.table(["rank", "Y0 pending", "W inserted", "W pending", "writes W→Y end", "Y pending",
                    "ms/block so far"], rows)
        # block writes ending during Y's decode: when each new block file appeared (its rename; `watch` polls every
        # 10 ms on each Mac), rank 0's shifted by the clock offset. Not mtimes: the store stamps those for its LRU.
        off_hi = float(self.clock.get("hi_offset_ms", 0) or 0)
        writes = []
        for r in (0, 1):
            for b in jsonl(f"{self.d}/watch-wy-rank{r}.jsonl"):
                if b.get("initial") or f"/rank{r}/" not in b["path"]:
                    continue
                t = b["seen_ms"] - (off_hi if r == 0 else 0)
                if t >= w["sent_ms"]:
                    writes.append((r, t))
        per_block = {}
        for r, p in ((0, p0), (1, p1)):
            lw = line(p, w) if p else None
            ly = line(p, y) if p else None
            src = ly or lw
            per_block[r] = (src["ssd_write_ms"] / src["ssd_writes"]) if src and src["ssd_writes"] else 5.0
        ys, ye = y["sent_ms"], y["end_ms"]
        first = ys + y["ttft_ms"]
        during = [(r, t) for r, t in writes if first <= t <= ye + per_block[r]]
        before = [(r, t) for r, t in writes if t < first]
        wins = [(t - per_block[r], t) for r, t in writes]
        under, clear = [], []
        for a, b, v in per_token(y["events"]):
            a, b = ys + a, ys + b
            (under if any(s < b and e > a for s, e in wins) else clear).append(v)
        last = max((t for _, t in writes), default=None)
        self.out(f"Block files that appeared since W's send: {len(writes)} (rank 0 {sum(1 for r, _ in writes if r == 0)}, "
                 f"rank 1 {sum(1 for r, _ in writes if r == 1)}); before Y's first token {len(before)}, during Y's "
                 f"decode {len(during)}; the last write {ms((last - first) if last else None)} ms after Y's first "
                 f"token (rank 0 host clock offset {off_hi:.0f} ms applied).")
        self.out()
        self.table(
            ["request", "decode p50 ms/token", "tokens", "note"],
            [
                ["Y0 serve-off", f"{y0off['decode_p50_ms']:.2f}" if y0off and y0off.get("decode_p50_ms") else "-",
                 len(y0off["tokens"]) if y0off else "-", "no cache"],
                ["Y0 serve-on", f"{y0['decode_p50_ms']:.2f}", len(y0["tokens"]), "no write queued"],
                ["Y serve-on (behind W)", f"{y['decode_p50_ms']:.2f}", len(y["tokens"]), "W's writes queued"],
                ["  Y intervals under a write", f"{p50(under):.2f}" if under else "-", len(under),
                 "token gaps overlapping [appeared − ms/block, appeared] of any new block file"],
                ["  Y intervals clear", f"{p50(clear):.2f}" if clear else "-", len(clear), ""],
            ],
        )
        # W's writes in total, per rank: the store's write ms between Y0's line (before W) and Y's (after them)
        totals = []
        for r, p in ((0, p0), (1, p1)):
            l0, ly, lw = line(p, y0) if p else None, line(p, y) if p else None, line(p, w) if p else None
            if l0 and ly and lw:
                totals.append(f"rank {r}: {ly['ssd_writes'] - l0['ssd_writes']} writes, "
                              f"{ly['ssd_write_ms'] - l0['ssd_write_ms']:.1f} ms in total; W's insert {lw['insert_ms']:.0f} ms "
                              f"(on the MLX thread after W, before Y starts)")
        self.out("W's blocks: " + ("; ".join(totals) or "no prefix.jsonl lines") + ".")
        self.out()
        self.gate("decode under writes: Y0 baseline had no pending write", all(r[1] == 0 for r in rows) and bool(rows),
                  f"Y0 pending {[r[1] for r in rows]}")
        d = y["decode_p50_ms"] / y0["decode_p50_ms"] - 1
        self.gate("decode under writes: Y's decode p50 (behind W's insert and writes) within 5 % of Y0's", abs(d) <= 0.05,
                  f"Y {y['decode_p50_ms']:.2f} vs Y0 {y0['decode_p50_ms']:.2f} ms/token: {d:+.2%}")
        self.gate("decode under writes: writes overlapped Y's decode", bool(during),
                  f"{len(during)} block writes ended during Y's decode" if during else
                  f"no: all {len(writes)} ended before Y's first token (the last {ms(first - last) if last else '-'} ms "
                  "before it), so the writes stayed off the decode path in this run", info=not during)

    # ------------------------------------------------------------------ the corrupt block

    def corrupt(self):
        phase, case, keep = CORRUPT
        self.out(f"## A corrupt block on one rank ({phase} {case}: block {keep} damaged on rank {CORRUPT_RANK} only)")
        note = open(f"{self.d}/corrupt.txt").read().strip() if os.path.exists(f"{self.d}/corrupt.txt") else ""
        self.out(f"corrupt.txt: {note or 'missing'}")
        self.out()
        self.gate("corrupt: one block file was damaged before the restart", "corrupted " in note,
                  note[:200] or "no corrupt.txt")
        recs = self.phase_recs(phase)
        i = next((k for k, r in enumerate(recs) if r["case"] == case), None)
        lines = {r: self.prefix(phase, r) for r in (0, 1)}
        got = {r: (lines[r][i] if i is not None and i < len(lines[r]) else None) for r in (0, 1)}
        if i is None or not all(got.values()):
            self.gate(f"corrupt: {phase} {case} served with a prefix.jsonl line on both ranks", False, "missing")
            self.out()
            return
        rows = [[r, g["planned"], g["loaded"], g["agreed"], g["from_memory"], g["from_ssd"], g["inserted"]]
                for r, g in got.items()]
        self.table(["rank", "planned", "loaded", "agreed", "from memory", "from SSD", "inserted"], rows)
        full = len(recs[i].get("blocks", [])) * BLOCK
        a, b = got[CORRUPT_RANK], got[1 - CORRUPT_RANK]
        self.gate("corrupt: both ranks planned the whole chain", a["planned"] == b["planned"] == full,
                  f"planned {a['planned']} / {b['planned']}, chain {full}")
        self.gate("corrupt: the damaged rank loaded only the blocks before it, the other all",
                  a["loaded"] == keep and b["loaded"] == full // BLOCK,
                  f"rank {CORRUPT_RANK} loaded {a['loaded']}, rank {1 - CORRUPT_RANK} {b['loaded']}")
        self.gate("corrupt: the vote agreed < planned, the same on both ranks",
                  a["agreed"] == b["agreed"] == keep * BLOCK < a["planned"],
                  f"agreed {a['agreed']} / {b['agreed']}, planned {a['planned']}")
        cached = (recs[i].get("usage") or {}).get("prompt_tokens_details", {}).get("cached_tokens")
        self.gate("corrupt: cached_tokens = the agreed tokens", cached == a["agreed"], f"cached {cached}")
        run = self.runs.get(phase)
        log = f"{run}/rank{CORRUPT_RANK}/log" if run else ""
        rej = [l for l in strip(open(log, errors="replace").read()).splitlines() if "rejecting" in l] \
            if os.path.exists(log) else []
        self.gate(f"corrupt: rank {CORRUPT_RANK} logged exactly one rejected block file", len(rej) == 1,
                  rej[0].strip()[-160:] if rej else "no rejecting line")
        later = [r for r in recs[i + 1:]]
        self.out(f"Requests after it on the same launch: {', '.join(r['case'] for r in later) or 'none'} (their "
                 "hits and the ranks' agreement are gated in the cases; cold equality is informational on hits).")
        self.out()

    # ------------------------------------------------------------------ all

    def run(self):
        self.out(f"# Prefix-cache sweep: {os.path.basename(os.path.normpath(self.d))}")
        self.out()
        for f in ("install-after.txt", "git-rev.txt"):
            if os.path.exists(f"{self.d}/{f}"):
                self.out(f"- {f}: " + open(f"{self.d}/{f}").read().strip().splitlines()[0][:160])
        self.out()
        self.cases()
        self.overhead()
        self.ssd()
        self.decode()
        self.corrupt()
        self.out()
        self.health()
        self.out("## Gates")
        failed = [g for g in self.gates if not g[1] and not g[3]]
        for name, ok, detail, info in self.gates:
            self.out(f"- {'PASS' if ok else 'INFO' if info else 'FAIL'} {name}" + (f": {detail}" if detail else ""))
        self.out()
        hard = [g for g in self.gates if not g[3] or g[1]]
        self.out(f"{len(hard) - len(failed)} of {len(hard)} gates pass"
                 f" ({sum(1 for g in self.gates if g[3] and not g[1])} informational not met).")
        text = "\n".join(self.lines) + "\n"
        print(text, end="")
        with open(f"{self.d}/summary.md", "w") as f:
            f.write(text)
        return 1 if failed else 0


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return f"token {i}: {x} vs {y}"
    return f"lengths {len(a)} vs {len(b)}"


def strip(s):
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


def block_files():
    """This Mac's block files: of layout $LAYOUT (64 hex, as the sweep passes it) when set, else of every layout."""
    layout = os.environ.get("LAYOUT") or "*"
    if layout != "*" and not re.fullmatch(r"[0-9a-f]{64}", layout):
        sys.exit(f"LAYOUT must be a 64-hex layout sha, not {layout!r}")
    return sorted(glob.glob(f"{DATA}/prefix-cache/{layout}/rank*/*/*.blk"))


def blocks():
    for p in block_files():
        print(json.dumps({"path": p, "size": os.stat(p).st_size}))


def watch(seconds, name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        sys.exit(f"watch: bad stop-file name {name!r}")
    stop = f"{DATA}/{name}.stop"
    seen = set()
    end = time.time() + seconds
    first = True
    while time.time() < end and not os.path.exists(stop):
        now = time.time() * 1000
        for p in block_files():
            if p not in seen:
                seen.add(p)
                print(json.dumps({"path": p, "seen_ms": now, "initial": first}), flush=True)
        first = False
        time.sleep(0.01)
    if os.path.exists(stop):
        os.remove(stop)


def block_of(index, paths):
    """The one block file among `paths` whose header says block `index`."""
    hits = []
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, "rb") as f:
            head = f.read(HEADER_LEN)
        if len(head) == HEADER_LEN and head[:8] == MAGIC and struct.unpack_from("<I", head, INDEX_AT)[0] == index:
            hits.append(p)
    if len(hits) != 1:
        sys.exit(f"want exactly one block file of index {index} among {len(paths)}, found {len(hits)}: {hits}")
    return hits[0]


def checksum_ok(p):
    """Whether the file's trailing sha256 matches its header and payload (as the store's load checks)."""
    data = open(p, "rb").read()
    return hashlib.sha256(data[:-32]).digest() == data[-32:]


def corrupt(index, paths):
    p = block_of(index, paths)
    size = os.path.getsize(p)
    at = HEADER_LEN + (size - HEADER_LEN - 32) // 2  # mid-payload (the file ends with a 32-byte checksum)
    with open(p, "r+b") as f:
        f.seek(at)
        old = f.read(1)[0]
        f.seek(at)
        f.write(bytes([old ^ 0xFF]))
    print(f"corrupted {p} block {index}: byte {at} of {size} 0x{old:02x} -> 0x{old ^ 0xFF:02x}")


def ensure_corrupt(index, paths):
    """Leaves block `index` corrupt: checks its checksum fails, else corrupts it."""
    p = block_of(index, paths)
    if checksum_ok(p):
        print("checksum valid again: ", end="")
        corrupt(index, paths)
    else:
        print(f"still corrupted {p} block {index}: its checksum fails")


def main():
    a = sys.argv[1:]
    if a == ["blocks"]:
        blocks()
    elif len(a) == 3 and a[0] == "watch":
        watch(float(a[1]), a[2])
    elif len(a) >= 2 and a[0] == "corrupt":
        corrupt(int(a[1]), a[2:])
    elif len(a) >= 2 and a[0] == "ensure-corrupt":
        ensure_corrupt(int(a[1]), a[2:])
    elif a == ["clock"]:
        print(f"{time.time() * 1000:.1f}")
    elif len(a) == 1 and not a[0].startswith("-"):
        sys.exit(Report(a[0]).run())
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
