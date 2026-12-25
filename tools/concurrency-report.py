#!/usr/bin/env python3
"""The concurrency session's helper and report (tools/concurrency-session.sh).

  concurrency-report.py set-max-sequences FILE N   set leo.toml's `[serve] max_sequences = N` in FILE (text edit:
                                                   the rest of the file stays byte for byte)
  concurrency-report.py set-http-port FILE PORT    set leo.toml's `[ports] http = PORT` in FILE (text edit, as above;
                                                   the key must exist)
  concurrency-report.py clickhouse SINCE OUT       rank 0's leo.requests rows since SINCE (UTC, ISO 8601) as JSON
                                                   lines to OUT (URL LEO_CLICKHOUSE_URL, default 127.0.0.1:8123; user
                                                   LEO_CLICKHOUSE_USER, default `default`; password as
                                                   tools/clickhouse-apply.sh: LEO_CLICKHOUSE_PASSWORD or the 0600
                                                   file ~/.config/leo/clickhouse-password)
  concurrency-report.py SESSION_DIR                the report (Markdown on stdout); exit 1 when a gate failed

The report reads SESSION_DIR's client.jsonl (http_e2e's records, LEO_E2E_OUT), steps.txt, runs.txt (the session's
bench runs), phases.jsonl, mem-*.jsonl (tools/mem-sample.py per Mac) and clickhouse-requests.jsonl. Gates: every
exactness check passed; the drain cut a stream, refused new connections and both ranks exited 0 with a prefix flush
logged; single-stream speed at least 0.98x the session's own bench of the same build on the same prompts (the timed
128/2K runs: served tok/s / bench tok/s; the workload sets at one stream: the median over the prompts both ran of
served / bench, per prompt; a set without bench prompts, e.g. thinking, has no gate); TTFT alone at 16K <= 7.48 s
and 128K <= 62.7 s; memory available >= 24 GB on both Macs.
"""
import io
import tempfile
from contextlib import redirect_stdout
import json
import os
import re
import stat
import sys
import urllib.parse
import urllib.request

FLOOR_GB = 24.0
# design.md section 1 item 3 (TTFT alone, ms)
TTFT_GATE_MS = {16384: 7480.0, 131072: 62700.0}
# Single-stream served speed against the session's bench of the same build (no server, no engine): the least ratio.
SINGLE_RATIO = 0.98
# runs.txt's bench runs whose rates the gate reads.
BENCH_RUNS = {"d5-128", "d5-2k", "plain-128", "d5-work", "plain-work"}


def prompt_id(i):
    """A workload prompt's id as http_e2e (`humaneval/"humaneval-3"`) and bench (`humaneval-3`) write it."""
    return re.sub(r".*/", "", str(i)).strip('"')


def bench_rates(s):
    """The session's bench rates from runs.txt's bench runs (rank 0): timed {(config, prompt tokens): tok/s} and
    workload {(config, prompt id): tok/s}."""
    timed, work = {}, {}
    path = os.path.join(s, "runs.txt")
    if not os.path.exists(path):
        return timed, work
    for line in open(path):
        name, _, d = line.strip().partition("=")
        name = name[len("bench-"):] if name.startswith("bench-") else None
        if name not in BENCH_RUNS or not d:
            continue
        for e in jsonl(os.path.join(d, "rank0", "log")):
            t = e.get("timed") if e.get("event") == "bench" else None
            if t and t.get("tok_s") is not None:
                timed[(e.get("config"), t.get("prompt_tokens"))] = t["tok_s"]
        for p in jsonl(os.path.join(d, "rank0", "prompts.jsonl")):
            v = (p.get("stats") or {}).get("tok_s")
            if v is not None:
                work[(p.get("config"), prompt_id(p.get("id")))] = v
    return timed, work


def set_max_sequences(path, n):
    if int(n) < 1:
        sys.exit("max_sequences must be at least 1")
    with open(path) as f:
        lines = f.read().split("\n")
    header = re.compile(r"^\s*\[\[?\s*([^\]]+?)\s*\]\]?\s*(#.*)?$")
    key = re.compile(r"^\s*max_sequences\s*=")
    out, section, done, in_serve = [], None, False, False
    for line in lines:
        m = header.match(line)
        if m:
            if in_serve and not done:
                out.append("max_sequences = %d" % int(n))
                done = True
            section = m.group(1)
            in_serve = section == "serve"
            out.append(line)
            continue
        if in_serve and key.match(line):
            if not done:
                out.append("max_sequences = %d" % int(n))
                done = True
            continue
        out.append(line)
    if in_serve and not done:
        # [serve] is the last section: the key goes after its last non-blank line
        i = len(out)
        while i > 0 and out[i - 1].strip() == "":
            i -= 1
        out.insert(i, "max_sequences = %d" % int(n))
        done = True
    if not done:
        while out and out[-1].strip() == "":
            out.pop()
        out += ["", "[serve]", "max_sequences = %d" % int(n), ""]
    text = "\n".join(out)
    if not text.endswith("\n"):
        text += "\n"
    with open(path, "w") as f:
        f.write(text)


def set_http_port(path, port):
    if not 1024 <= int(port) <= 65535:
        sys.exit("the port must be in 1024..65535")
    with open(path) as f:
        lines = f.read().split("\n")
    header = re.compile(r"^\s*\[\[?\s*([^\]]+?)\s*\]\]?\s*(#.*)?$")
    key = re.compile(r"^(\s*http\s*=\s*)\d+(\s*(#.*)?)$")
    section, done = None, 0
    for i, line in enumerate(lines):
        m = header.match(line)
        if m:
            section = m.group(1)
            continue
        k = key.match(line)
        if section == "ports" and k:
            lines[i] = "%s%d%s" % (k.group(1), int(port), k.group(2))
            done += 1
    if done != 1:
        sys.exit("%s: want exactly one `http = N` in [ports], found %d" % (path, done))
    with open(path, "w") as f:
        f.write("\n".join(lines))


def clickhouse_password():
    p = os.environ.get("LEO_CLICKHOUSE_PASSWORD", "")
    if p:
        return p
    path = os.path.expanduser("~/.config/leo/clickhouse-password")
    if not os.path.isfile(path):
        sys.exit("set LEO_CLICKHOUSE_PASSWORD or create %s (mode 0600)" % path)
    if os.stat(path).st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        sys.exit("%s must not be accessible to group or others (chmod 600 it)" % path)
    with open(path) as f:
        return f.readline().strip()


def clickhouse(since, out):
    if not re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", since):
        sys.exit("SINCE must look like 2026-12-03T10:00:00Z")
    url = os.environ.get("LEO_CLICKHOUSE_URL", "http://127.0.0.1:8123")
    sql = (
        "SELECT at, request_id, endpoint, decode_mode, stream, prompt_tokens, cached_tokens, completion_tokens, "
        "concurrency, queue_ms, prefill_ms, ttft_ms, decode_tok_s, total_ms, finish_reason, client_disconnect, error "
        "FROM leo.requests FINAL WHERE rank = 0 AND at >= parseDateTime64BestEffort('%s', 3, 'UTC') "
        "ORDER BY at FORMAT JSONEachRow" % since.replace("T", " ").rstrip("Z")
    )
    req = urllib.request.Request(url + "/", data=sql.encode(), method="POST")
    req.add_header("X-ClickHouse-User", os.environ.get("LEO_CLICKHOUSE_USER", "default"))
    req.add_header("X-ClickHouse-Key", clickhouse_password())
    with urllib.request.urlopen(req, timeout=30) as r:
        body = r.read()
    with open(out, "wb") as f:
        f.write(body)


def jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def fmt(x, digits=1):
    if x is None:
        return "–"
    if isinstance(x, float):
        return "%.*f" % (digits, x)
    return str(x)


class Report:
    def __init__(self):
        self.lines = []
        self.failed = []

    def p(self, s=""):
        self.lines.append(s)

    def table(self, head, rows):
        self.p("| " + " | ".join(head) + " |")
        self.p("|" + "|".join("---" for _ in head) + "|")
        for r in rows:
            self.p("| " + " | ".join(fmt(x) for x in r) + " |")
        self.p()

    def gate(self, name, ok, detail=""):
        if ok is None:
            return "not run"
        if not ok:
            self.failed.append(name)
        return ("pass" if ok else "**FAIL**") + (" " + detail if detail else "")


def report(s):
    r = Report()
    ev = jsonl(os.path.join(s, "client.jsonl"))
    by = lambda name: [e for e in ev if e.get("event") == name]
    steps = open(os.path.join(s, "steps.txt")).read() if os.path.exists(os.path.join(s, "steps.txt")) else ""
    r.p("# Concurrency session %s" % os.path.basename(os.path.normpath(s)))
    r.p()

    # Steps with a nonzero exit code
    bad, cur = [], None
    for line in steps.splitlines():
        if line.startswith("== "):
            cur = line[3:]
        m = re.match(r"^rc=(\d+)$", line)
        # the report step's own exit code is this report's verdict, not a step that failed before it
        if m and m.group(1) != "0" and not (cur or "").startswith("report "):
            bad.append("%s (rc %s)" % (cur, m.group(1)))
    r.p("## Steps")
    r.p()
    r.p("Failed steps: " + (", ".join(bad) if bad else "none"))
    r.p()
    if bad:
        r.failed.append("steps")

    # Exactness
    r.p("## Exactness")
    r.p()
    rows = []

    def count(name, key=lambda e: e.get("config"), ok=lambda e: e.get("pass")):
        groups = {}
        for e in by(name):
            g = groups.setdefault(key(e), [0, 0])
            g[0] += 1
            g[1] += bool(ok(e))
        return groups

    for (cfg), (n, ok) in sorted(count("identity").items(), key=lambda x: str(x[0])):
        rows.append(["served == bench, one client", cfg, "%d/%d" % (ok, n), r.gate("identity " + str(cfg), ok == n)])
    for (cfg, k), (n, ok) in sorted(count("concurrent-identity", key=lambda e: (e.get("config"), e.get("streams"))).items(), key=str):
        rows.append(["served == bench, %s clients at once" % k, cfg, "%d/%d" % (ok, n), r.gate("concurrent %s %s" % (cfg, k), ok == n)])
    for e in by("sampled"):
        if "compared" in e:
            rows.append(["sampled == recorded", e.get("config"), "", r.gate("sampled " + str(e.get("config")), e.get("same"))])
    for (cfg), (n, ok) in count("shared-prefix", ok=lambda e: e.get("pass") or "written" in e).items():
        hits = [e.get("cached") for e in by("shared-prefix") if e.get("config") == cfg and not e.get("warmup") and "cached" in e]
        rows.append(["shared 16K prefix: hits == cold", cfg, "%d/%d, cached %s" % (ok, n, hits), r.gate("prefix " + str(cfg), ok == n)])
    for e in by("cancel-under-load"):
        rows.append(["cancel under load: " + str(e.get("case")), e.get("config"), e.get("error", ""), r.gate("cancel " + str(e.get("case")), e.get("pass"))])
    for e in by("preempt-under-load"):
        rows.append(["drain under load: " + str(e.get("request")), e.get("config"),
                     "%s %s ms after the signal" % (e.get("outcome"), fmt(e.get("after_signal_ms"), 0)),
                     r.gate("drain " + str(e.get("request")), e.get("pass"))])
    for e in by("preempt"):
        rows.append(["drain: a stream cut, new connection refused, clean exit", e.get("config"),
                     "cut %s, refused %s, exit %.1f s" % (e.get("cut"), e.get("refused"), e.get("exit_s") or 0),
                     r.gate("drain", bool(e.get("cut")) and e.get("refused") and e.get("clean_exit"))])
    m = re.search(r"flush_rank0=(\d+) flush_rank1=(\d+)", steps)
    if m:
        rows.append(["drain: prefix flush in both rank logs", "", "rank0 %s, rank1 %s" % m.groups(),
                     r.gate("flush", int(m.group(1)) > 0 and int(m.group(2)) > 0)])
    r.table(["Check", "Config", "Result", "Gate"], rows)

    # Speed alone
    r.p("## Speed")
    r.p()
    timed, work = bench_rates(s)
    r.p("One stream (`http_speed`, medians; bench = this session's timed bench of the same build, no server):")
    r.p()
    rows = []
    for e in by("http-speed-summary"):
        n = e.get("prompt_tokens")
        v = e.get("tok_s_span_median")
        b = timed.get((e.get("config"), n))
        gates = []
        if n in TTFT_GATE_MS:
            gates.append(r.gate("ttft %s" % n,
                                e.get("ttft_ms_median") is not None and e["ttft_ms_median"] <= TTFT_GATE_MS[n],
                                "(<= %.0f ms)" % TTFT_GATE_MS[n]))
        ratio = v / b if v is not None and b else None
        if ratio is not None:
            gates.append(r.gate("single %s %s" % (e.get("config"), n), ratio >= SINGLE_RATIO,
                                "(%.3fx bench, >= %.2fx)" % (ratio, SINGLE_RATIO)))
        rows.append([e.get("config"), n, e.get("runs"), e.get("ttft_ms_median"), v, b, "; ".join(gates)])
    r.table(["Config", "Prompt tokens", "Runs", "TTFT ms", "tok/s (span)", "bench tok/s", "Gate"], rows)

    r.p("Several streams (`concurrent_speed`; per-stream tok/s = median of each request's span rate; aggregate = all "
        "completion tokens / wall). One stream is gated against this session's bench of the same prompts: the median "
        "over the prompts both ran of served / bench tok/s:")
    r.p()
    rows = []
    for e in sorted(by("concurrent-speed-summary"), key=lambda e: (str(e.get("config")), str(e.get("set")), e.get("streams") or 0)):
        sp = e.get("speed") or {}
        gate = ""
        if e.get("streams") == 1:
            ratios = []
            for q in by("concurrent-speed"):
                if (q.get("config"), q.get("set"), q.get("streams")) != (e.get("config"), e.get("set"), 1):
                    continue
                b = work.get((q.get("config"), prompt_id(q.get("id"))))
                # thinking requests share the gsm8k ids but are other requests: bench ran them without thinking
                if b and q.get("tok_s_span") is not None and q.get("set") != "thinking":
                    ratios.append(q["tok_s_span"] / b)
            m = median(ratios)
            gate = (r.gate("single %s %s" % (e.get("config"), e.get("set")), m >= SINGLE_RATIO,
                           "(median %.3fx bench over %d prompts, >= %.2fx)" % (m, len(ratios), SINGLE_RATIO))
                    if m is not None else "no bench prompts")
        rows.append([e.get("config"), e.get("set"), e.get("streams"), e.get("requests"), e.get("failed"),
                     e.get("ttft_ms_median"), e.get("ttft_ms_max"), sp.get("tok_s_p50"), sp.get("tok_s_pooled"),
                     e.get("aggregate_tok_s"), gate])
    r.table(["Config", "Set", "Streams", "Requests", "Failed", "TTFT p50 ms", "TTFT max ms", "Per-stream tok/s",
             "Pooled tok/s", "Aggregate tok/s", "Gate"], rows)

    # Memory
    r.p("## Memory available (tools/mem-sample.py, GB)")
    r.p()
    phases = {}
    for p in jsonl(os.path.join(s, "phases.jsonl")):
        phases.setdefault(p["phase"], {})[p["edge"]] = p["t_ms"]
    rows = []
    for host in ("a", "b"):
        samples = [x for x in jsonl(os.path.join(s, "mem-%s.jsonl" % host)) if "avail_gb" in x]
        if not samples:
            continue
        lo = min(x["avail_gb"] for x in samples)
        rows.append(["host-" + host, "session", lo, r.gate("memory host-%s" % host, lo >= FLOOR_GB)])
        for name, e in phases.items():
            inside = [x["avail_gb"] for x in samples if e.get("start", 0) <= x["t_ms"] <= e.get("end", 1 << 62)]
            if inside:
                rows.append(["host-" + host, name, min(inside), ""])
    r.table(["Mac", "Phase", "Min available GB", "Gate (>= 24)"], rows)

    # ClickHouse
    ch = jsonl(os.path.join(s, "clickhouse-requests.jsonl"))
    r.p("## ClickHouse leo.requests (rank 0, by `concurrency` at admission)")
    r.p()
    if not ch:
        r.p("No rows (see the clickhouse step in steps.txt).")
        r.p()
    else:
        groups = {}
        for row in ch:
            groups.setdefault(row.get("concurrency"), []).append(row)
        rows = []
        for k in sorted(groups, key=lambda x: (x is None, x)):
            g = groups[k]
            num = lambda f: [float(x[f]) for x in g if x.get(f) is not None]
            rows.append([k, len(g), median(num("queue_ms")), max(num("queue_ms") or [0.0]), median(num("ttft_ms")),
                         median(num("decode_tok_s")), sum(1 for x in g if x.get("client_disconnect")),
                         sum(1 for x in g if x.get("error"))])
        r.table(["Concurrency", "Requests", "queue_ms p50", "queue_ms max", "ttft_ms p50", "decode tok/s p50",
                 "Disconnects", "Errors"], rows)

    r.p("Result: " + ("all gates pass" if not r.failed else "FAILED: " + ", ".join(r.failed)))
    print("\n".join(r.lines))
    return 1 if r.failed else 0


def self_test():
    with tempfile.TemporaryDirectory() as s:
        def put(name, rows):
            with open(os.path.join(s, name), "w") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
        def verdict():
            with redirect_stdout(io.StringIO()):
                return report(s)
        put("client.jsonl", [{"event": "identity", "config": "d5", "pass": True}])
        for host in ("a", "b"):
            put("mem-%s.jsonl" % host, [{"avail_gb": 25}])
        assert verdict() == 0
        put("client.jsonl", [{"event": "identity", "config": "d5", "pass": False}])
        assert verdict() == 1
        put("client.jsonl", [{"event": "identity", "config": "d5", "pass": True}])
        for host in ("a", "b"):
            put("mem-%s.jsonl" % host, [{"avail_gb": 23}])
            assert verdict() == 1
            put("mem-%s.jsonl" % host, [{"avail_gb": 25}])
        failures = [
            {"event": "concurrent-identity", "config": "d5", "streams": 4, "pass": False},
            {"event": "sampled", "config": "d5", "compared": "sample", "same": False},
            {"event": "shared-prefix", "config": "d5", "pass": False},
            {"event": "cancel-under-load", "config": "d5", "case": "cancel", "pass": False},
            {"event": "preempt-under-load", "config": "d5", "request": "client", "pass": False},
            {"event": "preempt", "config": "d5", "cut": False, "refused": True, "clean_exit": True},
            {"event": "http-speed-summary", "config": "d5", "prompt_tokens": 16384, "ttft_ms_median": 8000},
            {"event": "http-speed-summary", "config": "d5", "prompt_tokens": 131072, "ttft_ms_median": 63000},
        ]
        for bad in failures:
            put("client.jsonl", [bad])
            assert verdict() == 1, bad
        put("client.jsonl", [])
        with open(os.path.join(s, "steps.txt"), "w") as f:
            f.write("== test\nrc=1\n")
        assert verdict() == 1
        with open(os.path.join(s, "steps.txt"), "w") as f:
            f.write("flush_rank0=0 flush_rank1=1\n")
        assert verdict() == 1
        with open(os.path.join(s, "steps.txt"), "w") as f:
            f.write("")
        os.makedirs(os.path.join(s, "bench", "rank0"))
        with open(os.path.join(s, "runs.txt"), "w") as f:
            f.write("bench-d5-128=" + os.path.join(s, "bench") + "\n")
        put("bench/rank0/log", [{"event": "bench", "config": "d5", "timed": {"prompt_tokens": 128, "tok_s": 100}}])
        put("client.jsonl", [{"event": "http-speed-summary", "config": "d5", "prompt_tokens": 128, "tok_s_span_median": 90}])
        assert verdict() == 1
    print("concurrency report self-test passed")


def main():
    a = sys.argv[1:]
    if a in (["--self-test"], ["self-test"]):
        self_test()
    elif len(a) == 3 and a[0] == "set-max-sequences":
        set_max_sequences(a[1], a[2])
    elif len(a) == 3 and a[0] == "set-http-port":
        set_http_port(a[1], a[2])
    elif len(a) == 3 and a[0] == "clickhouse":
        clickhouse(a[1], a[2])
    elif len(a) == 1 and os.path.isdir(a[0]):
        sys.exit(report(a[0]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
