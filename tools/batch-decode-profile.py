#!/usr/bin/env python3
"""The eight-stream served decode baseline (docs/ops.md, "Decode operator profile"): fixed prompts and seeds, a client
that keeps eight streams in decode, and the mix of the batched cycles by verify rows N and draft rows.

  tools/batch-decode-profile.py workload --out F.jsonl
  tools/batch-decode-profile.py run --workload F.jsonl --out CLIENT.jsonl [--url U] [--sets short,16k,64k] [--cap N] [--fresh TAG]
  tools/batch-decode-profile.py report --launch RUN_DIR:CLIENT.jsonl [--launch ...] [--cut TOKENS] [--versus] [--json]

`run` sends one cohort of eight requests per set (thinking, reasoning_effort high, which fixes T 1.0; top_p 0.95; the
case's seed) in arrival order, after two uncounted warm-ups that run together. A long set's streams share a prefix that a
primer request puts in the prefix cache first. When the first stream ends, the others are closed. The server must run
with `[serve] max_sequences = 8`; `--decode plain` launches work too.

`report` rebuilds the batched calls from each rank's `dspark_request` lines. The records hold no call number, but all live
streams take part in every call, so their records line up in one way only; it refuses a run where they do not, or where
the ranks differ. The steady window: the calls with all eight streams, from the one after the last stream's joining
call. All cycle statistics are of those calls. --cut ends the window as if the cap had been lower. --versus sets plain
launches against DSpark ones instead, in pairs with the same --fresh tag. A run with timeline or route files is traced: its
times are not production's; batch-cycle-report.py checks its calls against the engine's ticks.
"""
import argparse
import hashlib
import http.client
import importlib.util
import json
import math
import random
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path


def tool(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ops, profile, moe = tool("decode-ops-report"), tool("decode-profile"), tool("verify-moe-report")

STREAMS, ROW_CAP = 8, 32  # streams of a cohort; most verify rows of a call (MAX_BATCH_ROWS)
SHA256 = "3784141f86ed70c15e7a04c4bbd473d5925402f5c532e15c7d4b9656e6908dbd"  # of the workload file
CUTS = {"16k": 53_000, "64k": 228_000}  # characters of the shared prefix; with the rest about 16.2K and 63.6K tokens
EXCERPT = 3_400  # characters of each stream's own excerpt
PROSE = [
    "Plan, then write, a short story in three acts about a lighthouse keeper who finds a message in a bottle that he wrote "
    "himself. First work out the timeline, the two other characters, what each of them knows, and at least three possible "
    "endings with their weaknesses; choose one, and only then write about 2,000 words.",
    "As a historian, compare the decline of the Hanseatic League with that of the Venetian Republic. Weigh at least four "
    "competing explanations for each, say what evidence would tell them apart, and end with a carefully qualified thesis.",
    "Derive from first principles why the sky is blue and sunsets are red: the driven dipole, the wavelength dependence, the "
    "optical depth overhead and at the horizon, with numbers at 450, 550 and 650 nm. Check every step and explain why the "
    "sky is not violet.",
    "A coastal city of 90,000 must choose between a sea wall, managed retreat and restored wetlands. Work out a 40-year "
    "comparison with stated assumptions, discounting, three sea-level scenarios and who bears the costs; then write the "
    "council's briefing with a recommendation and the conditions that would change it.",
]
# A long set's streams: the excerpt each has to itself, and its question.
OWN = [
    ("crates/leo-server/src/stop.rs", "Design a streaming matcher for a thousand stop strings over a byte stream with bounded "
     "delay. Derive the automaton, prove that no output is emitted too early or held too long, and work through overlapping "
     "patterns and split UTF-8."),
    ("docs/leases.md", "State the safety and liveness properties of the protocol in the second excerpt as invariants, then look "
     "systematically for an interleaving of crashes, clock steps and retries that breaks one. Finish with a proof sketch."),
    ("crates/leo-obs/src/power.rs", "Treat the sampled quantity as a noisy signal. Derive an estimator of its mean and its "
     "uncertainty under autocorrelation and missing samples, compute a worked example by hand, and discuss aliasing."),
    ("tools/batching-report.py", "Criticise the statistics a report like this can support. Work out a power calculation for a paired "
     "comparison with 5 % noise and a 1 % effect, compare a bootstrap with a t interval, and give a pre-registration."),
    ("crates/leo-shm/src/format.rs", "Propose a successor of this binary layout that can be extended for ten years. Compare three "
     "encodings by alignment, endianness, checksums and partial writes, with byte-exact examples and a migration."),
    ("docs/vision-reference.md", "Derive how resizing an image to a grid of patches changes its frequency content. Work through "
     "bicubic weights numerically for one row, the aspect-ratio rounding and the worst-case error."),
    ("crates/leoctl/src/service.rs", "Write a play in one act whose characters are the processes in the second excerpt; before the "
     "dialogue, reason about each one's motives, the dramatic conflict and how the audience learns what a signal is."),
    ("crates/leo-tp/src/engram.rs", "Explain the memory-ordering argument this kind of code needs on a weakly ordered CPU. Construct "
     "litmus tests, enumerate their allowed outcomes, and decide for each access which ordering is the weakest correct one."),
]
BANDS = [("8", 8, 8), ("9–12", 9, 12), ("13–16", 13, 16), ("17–24", 17, 24), ("25–31", 25, 31), ("32", 32, 32)]
BURST_MS = 15.0  # two tokens further apart than this come from different calls
SLOW = 1.5  # a slow cycle takes this many times what its N lets expect
BLOCK, DRAWS = 10, 500  # consecutive cycles resampled together, and how often
CHAIN = 32  # pieces between two entries of a stream's digest chain


# --- workload ---------------------------------------------------------------------------------------------------------

def workload():
    git = lambda *a: subprocess.run(["git", *a], check=True, capture_output=True, text=True, cwd=Path(__file__).parent).stdout
    paths = ["docs/design.md"] + sorted(
        p for p in git("ls-tree", "--full-tree", "--name-only", profile.REV, "crates/leo-engine/src/").split() if p.endswith(".rs"))
    corpus = "\n\n".join(f"## {p}\n{git('show', f'{profile.REV}:{p}')}" for p in paths)
    cases = [dict(id=f"short-{i}", set="short", arrival=i, seed=26100 + i, content=q) for i, q in enumerate(profile.CODE + PROSE)]
    for s, (name, cut) in enumerate(CUTS.items()):
        if len(corpus) < cut:
            raise ValueError(f"the corpus has only {len(corpus)} characters")
        prefix = f"First excerpt:\n{corpus[:cut]}\n\n"
        cases.append(dict(id=f"{name}-primer", set=name, arrival=None, seed=26200 + 100 * s, content=prefix))
        for i, (path, question) in enumerate(OWN):
            own = git("show", f"{profile.REV}:{path}")[:EXCERPT]
            cases.append(dict(id=f"{name}-{i}", set=name, arrival=i, seed=26201 + 100 * s + i,
                              content=f"{prefix}Second excerpt, {path}:\n{own}\n\nQuestion: {question}"))
    return cases


# --- client -----------------------------------------------------------------------------------------------------------

def chain(pieces):
    """The running digest of the pieces after every CHAIN of them, then after all."""
    h, out = hashlib.sha256(), []
    for i, p in enumerate(pieces, 1):
        h.update(json.dumps(p, sort_keys=True).encode())
        if i % CHAIN == 0:
            out.append(h.hexdigest()[:16])
    return out, h.hexdigest()


class Stream(threading.Thread):
    """One request: connected at once, sent at `at` (perf_counter_ns) but not before the one it is `behind`, its SSE lines
    stamped as they arrive."""

    def __init__(self, url, case, cap, ended):
        super().__init__(daemon=True)
        self.case, self.cap, self.ended = case, cap, ended
        self.at, self.behind, self.went = 0, None, threading.Event()
        self.body = json.dumps(dict(
            model="deepseek-v4.1-flash", reasoning_effort="high", top_p=0.95, seed=case["seed"], max_tokens=cap, stream=True,
            stream_options={"include_usage": True}, messages=[{"role": "user", "content": case["content"]}])).encode()
        u = urllib.parse.urlsplit(url)
        self.conn = http.client.HTTPConnection(u.hostname, u.port, timeout=180)
        self.conn.connect()
        self.sock = self.conn.sock  # http.client drops its own reference when a response ends the connection
        self.lines, self.sent, self.error, self.closed = [], None, None, False

    def run(self):
        try:
            if self.behind:
                self.behind.went.wait()
            time.sleep(max(0, self.at - time.perf_counter_ns()) / 1e9)
            self.sent = time.perf_counter_ns()
            self.conn.request("POST", "/v1/chat/completions", self.body, {"Content-Type": "application/json"})
            self.went.set()
            res = self.conn.getresponse()
            if res.status != 200:
                raise OSError(f"HTTP {res.status}: {res.read()[:300]!r}")
            for line in iter(res.readline, b""):
                stamp = time.perf_counter_ns()
                if line.startswith(b"data:"):
                    self.lines.append((stamp, line[5:].strip()))
                    if self.lines[-1][1] == b"[DONE]":
                        break
        except (OSError, ValueError, AttributeError, http.client.HTTPException) as e:
            if not self.closed:
                self.error = f"{type(e).__name__}: {e}"
        finally:
            self.went.set()
            self.ended.set()
            self.conn.close()

    def close(self):
        """Hangs up; the server cancels the request when it notices."""
        self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def record(self, epoch, kind):
        stamps, pieces, usage, finish, rid = [], [], None, None, None
        done = bool(self.lines) and self.lines[-1][1] == b"[DONE]"
        for stamp, data in self.lines:
            if data == b"[DONE]":
                continue
            v = json.loads(data)
            if "error" in v:
                self.error = self.error or str(v["error"])
                break
            rid, usage = v["id"], v.get("usage") or usage
            for c in v.get("choices", []):
                finish = c.get("finish_reason") or finish
                part = {k: c["delta"][k] for k in ("content", "reasoning_content") if c.get("delta", {}).get(k)}
                if part:
                    stamps.append((stamp - epoch) / 1e6)
                    pieces.append(part)
        if not self.error and not (done and finish and usage):
            self.error = "incomplete response" if not self.closed else None if stamps else "closed before its first token"
        links, sha = chain(pieces)
        return dict(id=self.case["id"], set=self.case["set"], kind=kind, arrival=self.case["arrival"], seed=self.case["seed"],
                    cap=self.cap, response_id=rid, finish=finish if done else "cancelled", error=self.error, usage=usage,
                    sent_ms=self.sent and (self.sent - epoch) / 1e6, stamps_ms=stamps, sha256=sha, chain=links)


def together(url, cases, cap, spacing_ms, drain):
    """Runs the cases as one cohort; returns its streams, all ended."""
    ended = threading.Event()
    streams = [Stream(url, c, cap, ended) for c in cases]
    start = time.perf_counter_ns() + 5_000_000
    for i, s in enumerate(streams):
        s.at, s.behind = start + round(i * spacing_ms * 1e6), streams[i - 1] if i else None
        s.start()
    ended.wait()
    if not drain or any(s.error for s in streams):
        for s in streams:
            if s.is_alive():
                s.close()
    for s in streams:
        s.join()
    return streams


def run(a):
    data = Path(a.workload).read_bytes()
    cases = [json.loads(x) for x in data.splitlines()]
    if a.fresh:
        shift = int(hashlib.sha256(a.fresh.encode()).hexdigest()[:6], 16)
        cases = [dict(c, seed=c["seed"] + shift, content=f"Document index: {a.fresh}.\n\n{c['content']}") for c in cases]
    sets = a.sets.split(",")
    if missing := set(sets) - {c["set"] for c in cases}:
        raise SystemExit(f"no such set: {', '.join(sorted(missing))}")
    epoch = time.perf_counter_ns()
    with open(a.out, "w") as f:
        def put(x):
            f.write(json.dumps(x) + "\n")
            f.flush()

        put(dict(event="client", unix_ns=time.time_ns(), workload_sha256=hashlib.sha256(data).hexdigest(), cap=a.cap,
                 spacing_ms=a.spacing_ms, sets=sets, fresh=a.fresh))

        def cohort(which, cap, kind):
            for s in together(a.url, which, cap, a.spacing_ms, kind != "stream"):
                r = s.record(epoch, kind)
                put(r)
                if r["error"]:  # the cohort is of no use (the report leaves it out); the next one may be
                    print(f"{r['id']} ({kind}): {r['error']}", file=sys.stderr)

        warm = [dict(c, content=f"Warm-up {i}. {c['content']}") for i, c in enumerate(cases[:2])]
        cohort(warm, 256, "warmup")
        for name in sets:
            mine = [c for c in cases if c["set"] == name]
            if primer := [c for c in mine if c["arrival"] is None]:
                cohort(primer, 1, "primer")
            time.sleep(a.pause_s)
            cohort(sorted((c for c in mine if c["arrival"] is not None), key=lambda c: c["arrival"]), a.cap, "stream")
            time.sleep(a.pause_s)  # until the server has dropped the closed streams; the report checks that it had


# --- one launch -------------------------------------------------------------------------------------------------------

DEPTH, ROWS, ACCEPTED, MS, CALL_ROWS, CALL_STREAMS, OTHERS, DRAFT_ROWS = range(8)
ENDED = re.compile(r'sequence ended id=(\d+) .*mode="(\w+)"')


def signature(x):
    """What all members of a call record alike: its rows, streams, draft rows and emitted tokens."""
    return x[CALL_ROWS], x[CALL_STREAMS], x[DRAFT_ROWS], x[OTHERS] + x[ACCEPTED] + 1


def align(traces):
    """{stream: records} -> the calls in order, each {stream: index of its record}. The streams' runs of records are shifted
    against each other until every call's members agree; raises when that cannot be done or a call's sums do not hold."""
    left = {k: [signature(x) for x in t] for k, t in traces.items() if t}
    first = max(left, key=lambda k: len(left[k]))
    at, seen = {first: 0}, dict(enumerate(left.pop(first)))
    while left:
        found = None
        for k, mine in left.items():
            fits = []
            for off in range(min(seen) - len(mine) + 1, max(seen) + 1):
                both = [(i, seen[off + i]) for i in range(max(0, min(seen) - off), min(len(mine), max(seen) + 1 - off)) if off + i in seen]
                if both and all(mine[i] == s and s[1] > 1 for i, s in both):
                    fits.append((len(both), off))
            if fits and (found is None or max(fits) > found[0]):
                found = max(fits), k
        if found is None:
            raise ValueError(f"the records of {sorted(left)} line up with no other stream's")
        (_, off), k = found
        at[k] = off
        seen.update({off + i: s for i, s in enumerate(left.pop(k))})
    calls = []
    for t in sorted(seen):
        members = {k: t - off for k, off in at.items() if 0 <= t - off < len(traces[k])}
        recs = [traces[k][i] for k, i in members.items()]
        rows, streams, drafts, tokens = seen[t]
        after = [traces[k][i + 1][DEPTH] for k, i in members.items() if i + 1 < len(traces[k])]
        if (len(recs) != streams or sum(x[ROWS] for x in recs) != rows or sum(x[ACCEPTED] + 1 for x in recs) != tokens
                or sum(after) > drafts or len(after) == streams and sum(after) != drafts):
            raise ValueError(f"call {t - min(seen)}: {len(recs)} records for {streams} streams, {rows} rows, {tokens} tokens, "
                             f"{drafts} draft rows do not add up")
        calls.append(members)
    return calls


def bursts(stamps):
    """The times of the bursts in sorted stamps: one per call."""
    return [b for a, b in zip([-1e9, *stamps], stamps) if b - a > BURST_MS]


def launch(spec, cut=None):
    """One launch: its cohorts by set, and how it was checked. Raises on any mismatch between the ranks or with the client."""
    run_dir, client = spec.rsplit(":", 1)
    run_dir = Path(run_dir)
    head, *clients = ops.jsonl(client)
    logs = [run_dir / f"rank{r}" / "log" for r in (0, 1)]
    ranks = []
    for path in logs:
        recs, ends = profile.requests(path)
        text = path.read_text(errors="replace")
        for m in ENDED.finditer(text):
            ends[int(m[1])]["mode"] = m[2]
        ranks.append(({r["id"]: r for r in recs}, ends, text))
    admitted = re.search(r"admission max_sequences=(\d+)", ranks[0][2])
    if not admitted or int(admitted[1]) != STREAMS:  # with eight places, nothing can prefill while eight streams decode
        raise ValueError(f"{run_dir.name}: max_sequences is not {STREAMS}: a prefill may have run inside the window")
    throttles = sorted(set(re.findall(r"throttle changed throttle=(\S+)", ranks[0][2])) - {"none"})
    out = dict(run=run_dir.name, head=head, sets={}, notes=[], traced=False, throttles=throttles)
    cohorts, last = [], None
    for c in clients:
        if (c["set"], c["kind"]) != last:
            last = c["set"], c["kind"]
            cohorts.append([])
        cohorts[-1].append(c)
        if c.get("error") or not c["response_id"]:
            c.update(rid=math.inf, end=dict(mode=None))
            continue
        c["rid"] = int(c["response_id"].rsplit("-", 1)[1])
        end = [e.get(c["rid"]) for _, e, _ in ranks]
        rec = [r.get(c["rid"], dict(trace=[], conf=[], tokens=0)) for r, _, _ in ranks]
        untimed = [[x[:MS] + x[MS + 1:] for x in r["trace"]] for r in rec]
        if None in end or end[0] != end[1] or untimed[0] != untimed[1] or rec[0]["conf"] != rec[1]["conf"]:
            raise ValueError(f"{run_dir.name}: {c['id']}: the ranks differ, or did not end it")
        extra = end[0]["tokens"] - (c["usage"]["completion_tokens"] if c["usage"] else len(c["stamps_ms"]))
        if extra < 0 or c["usage"] and extra > 1:  # the client's usage leaves out the EOS token the rank counts
            raise ValueError(f"{run_dir.name}: {c['id']}: the ranks emitted {end[0]['tokens']} tokens, the client saw {extra} fewer")
        c.update(trace=rec[0]["trace"], ms1=[x[MS] for x in rec[1]["trace"]], end=end[0],
                 before=rec[0]["tokens"] - sum(x[ACCEPTED] + 1 for x in rec[0]["trace"]))
    out["plain"] = all(c["end"]["mode"] != "dspark" for c in clients)
    routes = route_blocks(run_dir, out["notes"])
    out["traced"] = routes is not None or (run_dir / "rank0" / "serve-timeline.jsonl").exists()
    why = {}
    for reqs in cohorts:
        name = reqs[0]["set"]
        if reqs[0]["kind"] != "stream":
            continue
        if len(reqs) != STREAMS or any(c["rid"] == math.inf for c in reqs):
            why[name] = "; ".join(f"{c['id']}: {c.get('error')}" for c in reqs if c["rid"] == math.inf) or f"{len(reqs)} records"
            continue
        if not out["plain"] and not all(c["trace"] for c in reqs):
            why[name] = "a stream has no cycle"
            continue
        calls = [] if out["plain"] else align({c["id"]: c["trace"] for c in reqs})
        by_id = {c["id"]: c for c in reqs}
        for k, members in enumerate(calls):
            recs = {i: by_id[i]["trace"][j] for i, j in members.items()}
            one = next(iter(recs.values()))
            calls[k] = dict(members=members, recs=recs, n=one[CALL_ROWS], streams=one[CALL_STREAMS], drafts=one[DRAFT_ROWS], tokens=signature(one)[3],
                            ms0=max(x[MS] for x in recs.values()), ms1=max(by_id[i]["ms1"][j] for i, j in members.items()))
            if routes is not None and one[CALL_STREAMS] > 1:
                keys = {(by_id[i]["rid"], j) for i, j in members.items()}
                b = routes.get(min(keys))
                calls[k]["block"] = b if b and {(s["id"], s["cycle"]) for s in b["streams"]} == keys else None
        s = dict(name=name, reqs=reqs, calls=calls)
        try:
            window(s, out["plain"], cut)
        except LookupError as e:
            why[name] = str(e)
            continue
        late = slow(s["window"]) if s["window"] else ()
        for i, c in enumerate(s["window"]):
            c.update(at=i, slow=i in late)
        out["sets"][name] = s
    out["notes"] += [f"{run_dir.name}: {name}: LEFT OUT: {x}" for name, x in why.items()]
    if not out["sets"]:
        raise ValueError(f"{run_dir.name}: no complete cohort: {why}")
    return out


def route_blocks(run_dir, notes):
    """{(request, cycle): its verify block} from verify-moe.jsonl; None without the files."""
    paths = [run_dir / f"rank{r}" / "verify-moe.jsonl" for r in (0, 1)]
    if not all(p.exists() for p in paths):
        return None
    loaded = [moe.load(p, r) for r, p in enumerate(paths)]
    problems = [f"rank {r}: {w}" for r, x in enumerate(loaded) for w in moe.integrity(x)]
    if differ := moe.compare_ranks(*loaded):
        raise ValueError(f"{run_dir.name}: the ranks' routes differ: {differ[0]}")
    notes.append(f"{run_dir.name}: routes " + ("complete on both ranks" if not problems else "INCOMPLETE: " + "; ".join(problems)))
    return {(s["id"], s["cycle"]): b for b in loaded[0][3] for s in b["streams"]}


def window(s, plain, cut=None):
    """Finds the steady window of a cohort: its calls, and its bounds on the client's clock. LookupError: there is none.
    cut: as if the streams' cap had been this many tokens."""
    reqs = s["reqs"]
    if plain:
        lo = max(c["stamps_ms"][0] for c in reqs)
        hi = min(c["stamps_ms"][:cut][-1] for c in reqs if c["finish"] != "cancelled" or cut and len(c["stamps_ms"]) >= cut)
        s.update(window=[], outside=None)
    else:
        full = [k for k, c in enumerate(s["calls"]) if c["streams"] == STREAMS]
        # A stream's first record is its joining cycle (one row, no drafts).
        joined = max(next(k for k, c in enumerate(s["calls"]) if c["members"].get(r["id"]) == 0) for r in reqs)
        full = [k for k in full if k > joined]
        if cut:  # up to the call in which the first stream reaches it
            made = lambda c, j: c["before"] + sum(x[ACCEPTED] + 1 for x in c["trace"][:j + 1])
            ends = [k for k in full if any(made(c, s["calls"][k]["members"][c["id"]]) >= cut for c in reqs)]
            full = [k for k in full if not ends or k <= ends[0]]
        if not full or full != list(range(full[0], full[-1] + 1)):
            raise LookupError(f"no contiguous run of calls with {STREAMS} streams")
        s.update(window=s["calls"][full[0]:full[-1] + 1], outside=len(s["calls"]) - len(full))

        def when(k):  # each stream's last token of call k; a piece that held back a split character shifts one stream only
            out = []
            for c in reqs:
                j = s["calls"][k]["members"][c["id"]]
                i = c["before"] + sum(x[ACCEPTED] + 1 for x in c["trace"][:j + 1]) - 1
                out += c["stamps_ms"][i:i + 1]
            if len(out) < STREAMS // 2:
                raise LookupError("the client has no stamps for the end of the window")
            return statistics.median_low(out)

        lo, hi = when(full[0] - 1), when(full[-1])
    if hi <= lo:
        raise LookupError("the first stream ended before the last one started")
    lo, hi = lo + BURST_MS / 2, hi + BURST_MS / 2
    s.update(ms=hi - lo, gaps=[], pieces={})
    for c in reqs:
        inside = [t for t in c["stamps_ms"] if lo < t <= hi]
        before = [t for t in c["stamps_ms"] if t <= lo][-1:]
        s["gaps"].append([b - a for a, b in zip(before + inside, inside)])
        s["pieces"][c["id"]] = len(inside)
    ends = bursts(sorted(t for c in reqs for t in c["stamps_ms"] if lo - BURST_MS < t <= hi))
    s["periods"] = [b - a for a, b in zip(ends, ends[1:])]
    if not plain:
        if len(s["periods"]) == len(s["window"]):
            for c, p in zip(s["window"], s["periods"]):
                c["period"] = p
        tokens = Counter()
        for c in s["window"]:
            tokens.update({k: x[ACCEPTED] + 1 for k, x in c["recs"].items()})
        s["pieces"] = dict(tokens)


# --- report -----------------------------------------------------------------------------------------------------------

pct = lambda x: f"{x:.1%}"
three = lambda x: ops.num(x, 3)
one = lambda x: ops.num(x, 1)
q = ops.quantile


def normal(m):
    """The coefficients from normal equations [X'X | X'y]; None for a column that is empty or depends on those before it."""
    m, used = list(m), set()
    whole = [row[i] for i, row in enumerate(m)]
    for i, size in enumerate(whole):
        if m[i][i] <= 1e-9 * size:
            continue
        used.add(i)
        for k in range(len(m)):
            if k != i and m[k][i]:
                f = m[k][i] / m[i][i]
                m[k] = [a - f * b for a, b in zip(m[k], m[i])]
    return [row[-1] / row[i] if i in used else None for i, row in enumerate(m)]


def solve(rows, ys):
    """Least squares; None when a column is constant or depends on the others."""
    n = len(rows[0])
    out = normal([[sum(r[i] * r[j] for r in rows) for j in range(n)] + [sum(r[i] * y for r, y in zip(rows, ys))] for i in range(n)])
    return None if None in out else out


def band(n):
    return next(name for name, lo, hi in BANDS if lo <= n <= hi)


def end_to_end(cells):
    rows = []
    for name, cohorts in cells:
        ms = sum(s["ms"] for s in cohorts)
        each = [1e3 * n / s["ms"] for s in cohorts for n in s["pieces"].values()]
        gaps = [g for s in cohorts for one_ in s["gaps"] for g in one_]
        steps = [g for g in gaps if g > BURST_MS]
        periods = [p for s in cohorts for p in s["periods"]]
        tokens = sum(sum(s["pieces"].values()) for s in cohorts)
        rows.append(dict(cell=name, s=ms / 1e3, tokens=tokens, rate=1e3 * tokens / ms, each=statistics.fmean(each), least=min(each), most=max(each),
                         mean=ms * STREAMS / tokens, gap=[q(gaps, x) for x in (0.5, 0.95, 0.99, 1)],
                         step=[q(steps, x) for x in (0.5, 0.95, 0.99, 1)], within=1 - len(steps) / len(gaps),
                         period=[statistics.fmean(periods), q(periods, 0.5), q(periods, 0.95)], tag="direct"))
    four = lambda x: " / ".join(ops.num(v) for v in x)
    return ops.table("End to end, by the client's stamps", [
        ("cell", "Cell", str), ("s", "window s", one), ("tokens", "tokens", str), ("rate", "tok/s", one), ("each", "per stream", ops.num),
        ("least", "slowest", ops.num), ("most", "fastest", ops.num), ("mean", "ms per token, mean", ops.num),
        ("gap", "token gap p50 / p95 / p99 / max", four), ("within", "gaps inside a burst", pct),
        ("step", "burst gap p50 / p95 / p99 / max", four), ("period", "cycle period mean / p50 / p95", four)], rows,
        "Tokens arrive in bursts, one per stream and cycle, so most token gaps are near zero and the burst gap is what a reader sees. "
        "The period runs from one burst of all streams to the next.")


def slow(calls):
    """The indices of the slow cycles: against the line in N with the least absolute deviations, which a tail does not move."""
    line, weights = None, [1.0] * len(calls)
    for _ in range(50):  # reweighted least squares
        line = solve([(w, w * c["n"]) for w, c in zip(weights, calls)], [w * c["ms0"] for w, c in zip(weights, calls)])
        if line is None:  # one N only
            line = statistics.median(c["ms0"] for c in calls), 0
            break
        weights = [max(abs(c["ms0"] - line[0] - line[1] * c["n"]), 0.01) ** -0.5 for c in calls]
    return {i for i, c in enumerate(calls) if c["ms0"] > SLOW * (line[0] + line[1] * c["n"])}


def common_columns(calls):
    """What the cycle tables say of a group of calls, and its columns."""
    a, mean = [c["ms0"] for c in calls], lambda key: statistics.fmean(c[key] for c in calls)
    return dict(calls=len(calls), mean=mean("ms0"), p50=q(a, 0.5), p95=q(a, 0.95), r1=q([c["ms1"] for c in calls], 0.5), tokens=mean("tokens"),
                drafts=mean("drafts"), slow=sum(c["slow"] for c in calls), tag="direct")


COLUMNS = [("calls", "cycles", str), ("mean", "rank 0 mean ms", ops.num), ("p50", "p50", ops.num), ("p95", "p95", ops.num), ("r1", "rank 1 p50", ops.num),
           ("tokens", "tokens per cycle", ops.num), ("drafts", "draft rows", ops.num), ("slow", "slow cycles", str)]


def cycles_table(cells):
    rows = []
    for name, calls in cells:
        period = [c["period"] for c in calls if "period" in c]
        late, rest = ([c for c in calls if c["slow"] == x] for x in (True, False))
        row = dict(common_columns(calls), cell=name, n=statistics.fmean(c["n"] for c in calls), late=sum(c["ms0"] for c in late) / sum(c["ms0"] for c in calls),
                   even=1e3 * sum(c["tokens"] for c in rest) / sum(c["ms0"] for c in rest))
        rows.append(dict(row, each=row["tokens"] / STREAMS, rest=statistics.fmean(period) - row["mean"] if len(period) == len(calls) else None))
    return ops.table("Cycles in the steady window", [
        ("cell", "Cell", str), *COLUMNS, ("late", "their time share", pct), ("even", "tokens per s of the other cycles", one), ("each", "tokens per stream", three),
        ("n", "mean N", ops.num), ("rest", "period − cycle ms", ops.num)], rows,
        "A cycle's time is the longest of its streams' records: from the first stream's begin to the last one's end, inside the model call. "
        f"Slow: more than {SLOW} times its set's line in N with the least absolute deviations, in its launch; the records do not say why.")


def mix(title, calls, key):
    total, groups = sum(c["ms0"] for c in calls), defaultdict(list)
    for c in sorted(calls, key=lambda c: c["n"]):
        groups[key(c["n"])].append(c)
    rows = []
    for k, g in groups.items():
        ms = sum(c["ms0"] for c in g)
        rows.append(dict(common_columns(g), key=k, share=len(g) / len(calls), time=ms / total, rate=1e3 * sum(c["tokens"] for c in g) / ms))
    return ops.table(title, [("key", "N", str), ("share", "share", pct), ("time", "time share", pct), *COLUMNS, ("rate", "tokens per s of cycle time", one)], rows)


def widths(cells):
    rows = []
    for name, calls in cells:
        for what, values in (("R of a stream", [x[ROWS] for c in calls for x in c["recs"].values()]),
                             ("depth of its block", [x[DEPTH] for c in calls for x in c["recs"].values()]),
                             ("accepted drafts", [x[ACCEPTED] for c in calls for x in c["recs"].values()]),
                             ("draft rows of a call", [c["drafts"] for c in calls])):
            h = Counter(values)
            rows.append(dict(cell=name, what=what, counts=dict(sorted(h.items())), mean=statistics.fmean(values), tag="direct"))
    show = lambda h: ", ".join(f"{k}: {v / sum(h.values()):.1%}" for k, v in h.items())
    return ops.table("Widths and draft rows", [("cell", "Cell", str), ("what", "", str), ("mean", "mean", ops.num), ("counts", "shares", show)], rows)


def cap(cells):
    rows = []
    for name, calls in cells:
        full = [c for c in calls if c["n"] == ROW_CAP]
        row = dict(cell=name, calls=len(full) / len(calls), time=sum(c["ms0"] for c in full) / sum(c["ms0"] for c in calls),
                   after=statistics.fmean(c["n"] - STREAMS for c in calls), tag="direct")
        if all(c.get("block") for c in calls):
            by_call = [[s for s in c["block"]["streams"] if s["uncapped"] > s["width"]] for c in calls]
            cut = [s for some in by_call for s in some]
            row.update(before=row["after"] + sum(s["uncapped"] - s["width"] for s in cut) / len(calls), cut=sum(map(bool, by_call)) / len(calls),
                       streams=len(cut), kept=sum(s["outcome"]["accepted"] == s["width"] - 1 for s in cut) / len(cut) if cut else None)
        rows.append(row)
    return ops.table("The row cap", [("cell", "Cell", str), ("calls", f"calls at {ROW_CAP}", pct), ("time", "time share", pct), ("before", "ΣK before", ops.num),
                                     ("after", "ΣK after", ops.num), ("cut", "calls cut", pct), ("streams", "streams cut", str), ("kept", "all kept accepted", pct)], rows,
                     f"ΣK: drafts verified per call. The cap acts only on calls it leaves at exactly {ROW_CAP} rows. What it cut is known only with the route log "
                     "(`uncapped`). “All kept accepted”: the share of cut streams where the cut can have cost a token.")


def steps_in_n(launches):
    """Cycle ms by an indicator per N, a slope per draft row and a level per set and per launch, without the slow cycles."""
    windows = [(x["run"], name, [c for c in s["window"] if not c["slow"]]) for x in launches for name, s in x["sets"].items()]
    calls = [c for *_, w in windows for c in w]
    ns, middle = sorted({c["n"] for c in calls}), statistics.fmean(c["drafts"] for c in calls)
    runs, sets = (list(dict.fromkeys(w[i] for w in windows)) for i in (0, 1))
    names = [("n", n) for n in ns] + [("slope", None)] + [("set", s) for s in sets[1:]] + [("run", r) for r in runs[1:]]
    column, size = {name: i for i, name in enumerate(names)}, len(names)
    blocks, holds = [], defaultdict(set)  # per window its blocks' normal equations, flat; which blocks hold an N
    for run, name, w in windows:
        mine = defaultdict(lambda: [0.0] * (size * (size + 1)))
        for c in w:
            x = [(column["n", c["n"]], 1.0), (column["slope", None], c["drafts"] - middle)]
            x += [(column[key], 1.0) for key in (("set", name), ("run", run)) if key in column]
            m = mine[c["at"] // BLOCK]
            holds[c["n"]].add((run, name, c["at"] // BLOCK))
            for i, a in x:
                for j, b in x:
                    m[i * (size + 1) + j] += a * b
                m[i * (size + 1) + size] += a * c["ms0"]
        blocks.append(list(mine.values()))

    def fit(chosen):
        flat = [0.0] * (size * (size + 1))
        for m in chosen:
            flat = list(map(float.__add__, flat, m))
        out = {k: v for k, v in zip(names, normal([flat[i * (size + 1):(i + 1) * (size + 1)] for i in range(size)])) if v is not None}
        out.update({("step", n): out["n", n] - out["n", p] for p, n in zip(ns, ns[1:]) if ("n", n) in out and ("n", p) in out})
        return out

    best, rng, draws = fit([m for w in blocks for m in w]), random.Random(1), defaultdict(list)
    for _ in range(DRAWS):
        for k, v in fit([m for w in blocks for m in rng.choices(w, k=len(w))]).items():
            draws[k].append(v)

    def est(k, *of):  # without an interval when one of these N is in fewer than five blocks
        few = any(len(holds[n]) < 5 for n in of)
        return dict(value=best[k], lo=None if few else q(draws[k], 0.025), hi=None if few else q(draws[k], 0.975)) if k in best else None

    count = Counter(c["n"] for c in calls)
    rows = [dict(what=f"N = {n}", n=count[n], blocks=len(holds[n]), level=est(("n", n), n), step=est(("step", n), n, p), before=p, tag="inference")
            for p, n in zip([None, *ns], ns)]
    rows.append(dict(what="per draft row", n=len(calls), step=est(("slope", None)), tag="inference"))
    rows += [dict(what=f"{name} − {all_[0]}", step=est((kind, name)), tag="inference") for kind, all_ in (("set", sets), ("run", runs)) for name in all_[1:]]

    def show(e, sign="+"):
        text = f"{e['value']:{sign}.2f}"
        if e["lo"] is None:
            return text + " (few blocks)"
        return f"{text} [{e['lo']:{sign}.2f}, {e['hi']:{sign}.2f}]" + (" unresolved" if sign and e["lo"] <= 0 <= e["hi"] else "")

    return ops.table("Steps in N, without the slow cycles", [
        ("what", "", str), ("n", "cycles", str), ("blocks", "blocks", str), ("level", "ms at this N", lambda e: show(e, "")),
        ("before", "step from N =", str), ("step", "step or effect, ms", show)], rows,
        f"Rank 0's cycle ms, least squares over {len(calls)} cycles: a level per N, one slope per draft row, a level per set and per launch. The ms at an N are for "
        f"{sets[0]}, {runs[0]}, at {middle:.1f} draft rows. In brackets: 95 % of {DRAWS} draws that resample blocks of {BLOCK} consecutive cycles within each "
        "set and launch, each effect by itself (not simultaneous). The streams chose their N: a step also holds what else goes with a wider call. Leaving "
        "out cycles by their own time narrows the intervals.")


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def repeatability(launches):
    rows, ref = [], launches[0]
    for other in launches[1:]:
        for name in ref["sets"]:
            if name not in other["sets"] or other["head"].get("fresh") != ref["head"].get("fresh"):
                continue
            pair = ref["sets"][name], other["sets"][name]
            ra, rb = ({c["id"]: c for c in s["reqs"]} for s in pair)
            order_a, order_b = (sorted(r, key=lambda k: r[k]["rid"]) for r in (ra, rb))
            rate = [1e3 * sum(s["pieces"].values()) / s["ms"] for s in pair]
            row = dict(set=name, pair=f"{ref['run']} / {other['run']}", order=order_a == order_b, rate=rate, change=rate[1] / rate[0] - 1,
                       text=[CHAIN * common(ra[k]["chain"], rb[k]["chain"]) for k in ra], tag="direct")
            if not ref["plain"]:
                a, b = (s["window"] for s in pair)
                same = common(*([{k: (c["members"][k], *x[:MS]) for k, x in c["recs"].items()} for c in w] for w in (a, b)))
                per = [sum(c["recs"][k][ACCEPTED] + 1 for c in a[:same]) for k in ra]
                pa, pb = (Counter(c["n"] for c in w) for w in (a, b))
                row.update(calls=same, of=min(len(a), len(b)), tokens=per, cycles=[common(*([x[:MS] for x in r[k]["trace"]] for r in (ra, rb))) for k in ra],
                           mix=sum(abs(pa[n] / len(a) - pb[n] / len(b)) for n in {*pa, *pb}) / 2)
            rows.append(row)
    span = lambda x: f"{min(x)} … {max(x)}"
    return ops.table("Repeatability between launches", [
        ("set", "Set", str), ("pair", "Launches", str), ("order", "same admission order", str), ("calls", "window calls identical", str), ("of", "of", str), ("tokens", "tokens per stream in them", span),
        ("cycles", "a stream's cycles identical from its start", span), ("text", "its text identical, tokens at least", span), ("mix", "N mix distance", pct),
        ("rate", "tok/s", lambda x: " / ".join(map(one, x))), ("change", "change", lambda x: f"{x:+.2%}")], rows,
        "Identical: the same streams at the same cycle numbers with the same depth, R and accepted drafts, until the first difference. The mix "
        "distance is half the summed differences of the shares of each N (0: same mix, 100 %: disjoint).")


def routes(calls):
    """Routed experts of the verify blocks: per N, and per layer."""
    if not all(c.get("block") for c in calls):
        return []
    by_n, by_layer = defaultdict(list), defaultdict(list)
    for c in calls:
        for ly in c["block"]["layers"]:
            counts = list(ly["counts"].values())
            x = (*moe.passes("grouped", counts), Counter(min(n, 9) for n in counts))
            by_n[c["n"]].append(x)
            by_layer[ly["l"]].append(x)
    columns = [("blocks", "layers × calls", str), ("slots", "routes", one), ("unique", "experts U", one), ("mean", "routes per expert", ops.num), ("up", "Σ⌈n/2⌉", one),
               ("down", "Σ⌈n/4⌉", one), ("hist", "experts with n = 1, 2, …, 9+", lambda h: " / ".join(pct(v) for v in h))]

    def row(what, xs):
        h = sum((x[4] for x in xs), Counter())
        s, u, up, down = (statistics.fmean(x[i] for x in xs) for i in range(4))
        return dict(what=what, blocks=len(xs), slots=s, unique=u, mean=s / u, up=up, down=down, hist=[h[n] / sum(h.values()) for n in range(1, 10)], tag="direct")

    note = "Means per layer and call, of rank 0; the ranks' routes were compared. Σ⌈n/2⌉ and Σ⌈n/4⌉ are the grouped kernel's up and down work items: the passes over an expert's weights."
    return [ops.table(f"Verify routes by {what}", [("what", what, str), *columns], [row(k, xs) for k, xs in sorted(by.items())], note)
            for what, by in (("N", by_n), ("layer", by_layer))]


def launch_notes(launches):
    notes = [n for x in launches for n in x["notes"]]
    for x in launches:
        if x["head"]["workload_sha256"] != SHA256:
            notes.append(f"{x['run']}: NOT the fixed workload")
        if x["head"].get("fresh"):
            notes.append(f"{x['run']}: seeds and prompts shifted by “{x['head']['fresh']}”")
        if x["throttles"]:
            notes.append(f"{x['run']}: THROTTLED: {', '.join(x['throttles'])}")
    return notes


def periods(s):
    """One window's periods in either mode, as calls: a plain step makes a token per stream and has no draft."""
    late = SLOW * statistics.median(s["periods"])
    return [dict(c, period=c.get("period", c["ms0"])) for c in s["window"]] or \
        [dict(tokens=STREAMS, period=p, slow=p > late, n=STREAMS, drafts=0) for p in s["periods"]]


def speed(s):
    """One window of either mode: (tokens, ms) of it and of its periods that are not slow, and its periods."""
    each = periods(s)
    kept = [c for c in each if not c["slow"]]
    return dict(whole=(sum(s["pieces"].values()), s["ms"]), kept=(sum(c["tokens"] for c in kept), sum(c["period"] for c in kept)), calls=len(each), slow=len(each) - len(kept),
                period=[statistics.fmean(s["periods"]), q(s["periods"], 0.5), q(s["periods"], 0.95)], each=statistics.fmean(c["tokens"] for c in each),
                n=statistics.fmean(c["n"] for c in each))


def period_by_n(cells):
    """cells: [(set, plain, its periods)]; the inputs of a cost model."""
    rows = []
    for name, plain, calls in cells:
        for n in sorted({c["n"] for c in calls}):
            mine = [c for c in calls if c["n"] == n]
            kept = [c["period"] for c in mine if not c["slow"]]
            rows.append(dict(set=name, plain=plain, n=n, calls=len(mine), slow=len(mine) - len(kept), tokens=statistics.fmean(c["tokens"] for c in mine),
                             drafts=statistics.fmean(c["drafts"] for c in mine), period=[statistics.fmean(kept), q(kept, 0.5), q(kept, 0.95)] if kept else None,
                             sd=statistics.stdev(kept) if len(kept) > 1 else None, whole=statistics.fmean(c["period"] for c in mine), tag="direct"))
    return ops.table("Period by N", [
        ("set", "Set", str), ("plain", "Mode", lambda x: "plain" if x else "DSpark"), ("n", "N", str), ("calls", "steps or cycles", str), ("slow", "of them slow", str),
        ("period", "ms without the slow, mean / p50 / p95", lambda x: " / ".join(map(ops.num, x))), ("sd", "SD", ops.num), ("whole", "mean ms with them", ops.num),
        ("drafts", "draft rows", ops.num), ("tokens", "tokens", ops.num)], rows,
        "From one burst of tokens to the next by the client's stamps, the same for a plain step and a DSpark cycle. All launches pooled. Draft rows move with N.")


def versus(launches):
    """Plain launches against DSpark ones: the launches of one --fresh tag are paired in their order in time."""
    by_tag = defaultdict(lambda: ([], []))
    for x in sorted(launches, key=lambda x: x["run"]):  # a run directory's name starts with its time
        by_tag[x["head"].get("fresh") or "—"][x["plain"]].append(x)
    rows, calls = [], defaultdict(list)
    for tag, (fast, plain) in by_tag.items():
        if len(fast) != len(plain):
            raise ValueError(f"tag {tag}: {len(plain)} plain launches against {len(fast)} DSpark ones")
        for pair in zip(fast, plain):
            pair = sorted(pair, key=lambda x: x["run"])
            for name in [k for k in pair[0]["sets"] if k in pair[1]["sets"]]:
                rows += [dict(speed(x["sets"][name]), set=name, fresh=tag, place=place, run=x["run"], plain=x["plain"], tag="direct")
                         for place, x in zip(("first", "second"), pair)]
                for x in pair:
                    calls[name, x["plain"]] += periods(x["sets"][name])
    if not rows:
        raise ValueError("no set ran in both launches of a pair")
    ratios, sets = [], list(dict.fromkeys(r["set"] for r in rows))
    for name, tag in [(s, t) for s in sets for t in [*by_tag, "all"][len(by_tag) == 1:]] + [("all", "all")] * (len(sets) > 1):
        mine = [[r for r in rows if r["plain"] == mode and name in (r["set"], "all") and tag in (r["fresh"], "all")] for mode in (True, False)]
        if all(mine):
            (a, b), (even_a, even_b) = ([1e3 * sum(r[k][0] for r in some) / sum(r[k][1] for r in some) for some in mine] for k in ("whole", "kept"))
            ratios.append(dict(set=name, fresh=tag, pairs=len(mine[0]), rate=a, other=b, ratio=a / b, even=even_a / even_b, tag="direct"))
    cells = [(name, mode, calls[name, mode]) for name in sets for mode in (False, True)]
    if len(sets) > 1:
        cells += [("all", mode, [c for name in sets for c in calls[name, mode]]) for mode in (False, True)]
    head, per_s = [("set", "Set", str), ("fresh", "Fresh tag", str)], lambda x: one(1e3 * x[0] / x[1])
    return [ops.table("Plain against DSpark", [*head, ("pairs", "windows of each", str), ("rate", "plain tok/s", one), ("other", "DSpark tok/s", one),
                                               ("ratio", "plain ÷ DSpark", three), ("even", "without the slow periods", three)], ratios,
                      "Pooled: all tokens by all time, so a longer window counts more."),
            ops.table("The launches", [*head, ("place", "place in its pair", str), ("plain", "Mode", lambda x: "plain" if x else "DSpark"), ("run", "Launch", str),
                                       ("whole", "tok/s", per_s), ("kept", "without the slow periods", per_s), ("period", "period mean / p50 / p95 ms", lambda x: " / ".join(map(ops.num, x))),
                                       ("calls", "steps or cycles", str), ("slow", "slow", str), ("n", "mean N", ops.num), ("each", "tokens per period", ops.num)], rows,
                      f"Slow: over {SLOW} times the launch's line in N for DSpark, over {SLOW} times its median step for plain."),
            period_by_n(cells)]


def report(a):
    launches = [launch(x, a.cut) for x in a.launch]
    plain, traced = launches[0]["plain"], launches[0]["traced"]
    if any(x["traced"] != traced or x["plain"] != plain and not a.versus for x in launches):
        raise ValueError("traced and untraced launches, and without --versus plain and DSpark ones, are not pooled")
    if len({(x["head"]["workload_sha256"], min(x["head"]["cap"], a.cut or math.inf)) for x in launches}) > 1:
        raise ValueError("the launches ran different workloads or caps (see --cut)")
    notes = ["Traced: not production times." if traced else "Untraced."] + [f"Only until the first stream has {a.cut} tokens."] * bool(a.cut)
    notes += launch_notes(launches)
    if a.versus:
        return show(a, notes, versus(launches))
    sets = list(dict.fromkeys(k for x in launches for k in x["sets"]))
    cells = [("all", [s for x in launches for s in x["sets"].values()])] if len(sets) > 1 else []
    cells += [(k, [x["sets"][k] for x in launches if k in x["sets"]]) for k in sets]
    single = [(f"{x['run']}: {k}", [s]) for x in launches for k, s in x["sets"].items()] if len(launches) > 1 else []
    notes.insert(1, "Plain batched decode: only the client's stamps; a period is one batched step." if plain else "DSpark.")
    for x in launches:
        for k, s in x["sets"].items():
            by_arrival = [c["arrival"] for c in sorted(s["reqs"], key=lambda c: c["rid"])]
            text = f"{x['run']}: {k}: arrivals admitted as {by_arrival}"
            if not plain:
                text += f"; {len(s['window'])} calls in the window, {s['outside']} outside"
                if len(s["periods"]) != len(s["window"]):
                    text += f"; the client saw {len(s['periods'])} bursts there, so there is no period per call"
            notes.append(text)
    tables = [end_to_end(cells + single)]
    if len(launches) > 1:
        tables.append(repeatability(launches))
    if not plain:
        pooled, apart = ([(name, [c for s in group for c in s["window"]]) for name, group in some] for some in (cells, single))
        tables.append(cycles_table(pooled + apart))
        for view, keep in (("", lambda c: True), (", without the slow cycles", lambda c: not c["slow"])):
            for name, calls in pooled:
                tables.append(mix(f"Mix by band of N: {name}{view}", list(filter(keep, calls)), band))
            tables.append(mix(f"Mix by N: {pooled[0][0]}{view}", list(filter(keep, pooled[0][1])), str))
        tables += [widths(pooled), cap(pooled), steps_in_n(launches), *routes(pooled[0][1])]
    return show(a, notes, tables)


def show(a, notes, tables):
    rep = dict(report="batch", title="Eight streams in batched decode", notes=notes, tables=tables)
    print(json.dumps(ops.plain(rep), ensure_ascii=False) if a.json else ops.markdown(rep), end="\n" if a.json else "")
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("workload")
    p.add_argument("--out", required=True)
    p = sub.add_parser("run")
    p.add_argument("--workload", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--url", default="http://localhost:18080")
    p.add_argument("--sets", default="short,16k,64k")
    p.add_argument("--cap", type=int, default=768, help="max_tokens of each stream")
    p.add_argument("--spacing-ms", type=float, default=10.0, help="between two arrivals")
    p.add_argument("--pause-s", type=float, default=2.0, help="between two cohorts")
    p.add_argument("--fresh", metavar="TAG", help="other seeds and prompts, fixed by TAG, for text no launch has made before")
    p = sub.add_parser("report")
    p.add_argument("--launch", action="append", required=True, metavar="RUN_DIR:CLIENT.jsonl")
    p.add_argument("--json", action="store_true", help="the tables as JSON, unrounded and complete")
    p.add_argument("--cut", type=int, metavar="TOKENS", help="end each window when its first stream has this many tokens")
    p.add_argument("--versus", action="store_true", help="plain launches against DSpark ones, paired by their --fresh tag")
    a = ap.parse_args()
    if a.cmd == "workload":
        data = "".join(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n" for c in workload()).encode()
        got = hashlib.sha256(data).hexdigest()
        print(got)
        if got != SHA256:
            raise ValueError(f"the workload drifted: want {SHA256}")
        Path(a.out).write_bytes(data)
    else:
        {"run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as e:
        sys.exit(f"batch-decode-profile: {e}")
