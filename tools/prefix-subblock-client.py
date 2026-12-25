#!/usr/bin/env python3
"""The live client of the sub-block prefix-reuse sweep (tools/prefix-subblock-sweep.sh): sends the scripted chat requests
of tools/prefix-subblock-workloads.py to a running server, one at a time, streamed, and appends one JSON line per request.

  tools/prefix-subblock-client.py run --workloads DIR --names w1a,w2 --phase NAME --out FILE
        [--url URL] [--first N] [--limit N] [--only-session S] [--turn K] [--max-tokens N] [--pause SECONDS]
  tools/prefix-subblock-client.py decode --out FILE --phase NAME [--url URL] [--tokens N] [--tag T]
        a short plain streamed decode (no cache involved) of N tokens: the per-token interval for the interference case
  tools/prefix-subblock-client.py dry-run --workloads DIR --names w1a   prints the request list, sends nothing

A `run` line: {phase, workload, session, turn, prompt_tokens, completion_tokens, cached_tokens, ttft_ms (the first
event carrying a reasoning or content token), total_ms, tok_s ((n-1)/(t_last-t_first), n tokens), t_ms: [ms of each
token-carrying event], n: [tokens in each], finish, error}. `--first N` runs only each session's first N turns (the cold
arm). The requests are sent as generated (thinking mode, seed, logprobs, usage on): a record is the evidence for one
arm, joined to the offline reference (`PREFIX_REUSE_OUT/reference.jsonl`) by tools/prefix-subblock-report.py.
"""
import argparse
import http.client
import json
import os
import sys
import time
import urllib.parse


def stream(url, body, timeout):
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    data = json.dumps(body).encode()
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
    r = conn.getresponse()
    rec = {"t_ms": [], "n": [], "usage": {}, "finish": None}
    if r.status != 200:
        raise RuntimeError("HTTP %d: %s" % (r.status, r.read().decode(errors="replace")[:300]))
    done = False
    while True:
        line = r.readline()
        if not line:
            break
        line = line.decode().strip()
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            done = True
            break
        ev = json.loads(payload)
        if "error" in ev:
            raise RuntimeError("server error: %s" % payload[:300])
        if isinstance(ev.get("usage"), dict):
            rec["usage"] = ev["usage"]
        ch = (ev.get("choices") or [None])[0]
        if not ch:
            continue
        if ch.get("finish_reason"):
            rec["finish"] = ch["finish_reason"]
        delta = ch.get("delta") or {}
        lp = ch.get("logprobs") or {}
        n = len(lp.get("content") or []) + len(lp.get("reasoning_content") or [])
        if n == 0 and (delta.get("reasoning_content") or delta.get("content") or delta.get("tool_calls")):
            n = 1
        if n:
            rec["t_ms"].append((time.perf_counter() - t0) * 1e3)
            rec["n"].append(n)
    conn.close()
    if not done:
        raise RuntimeError("the stream ended without [DONE]")
    return rec


def summarize(rec):
    t, n = rec["t_ms"], rec["n"]
    out = {"ttft_ms": t[0] if t else None, "total_ms": t[-1] if t else None, "tok_s": None}
    total = sum(n)
    if len(t) > 1 and t[-1] > t[0]:
        out["tok_s"] = (total - n[0]) * 1000.0 / (t[-1] - t[0])
    u = rec["usage"]
    out["prompt_tokens"] = u.get("prompt_tokens")
    out["completion_tokens"] = u.get("completion_tokens")
    out["cached_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    return out


def requests(dirpath, names, first=None, only_session=None, only_turn=None):
    for name in names:
        with open(os.path.join(dirpath, name + ".jsonl")) as f:
            for ln in f:
                v = json.loads(ln)
                if first is not None and v["turn"] > first:
                    continue
                if only_turn is not None and v["turn"] != only_turn:
                    continue
                if only_session is not None and v["session"] != only_session:
                    continue
                yield v


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "dry-run"):
        p = sub.add_parser(name)
        p.add_argument("--workloads", required=True)
        p.add_argument("--names", required=True)
        p.add_argument("--phase", default="dry")
        p.add_argument("--out")
        p.add_argument("--url", default="http://127.0.0.1:18080")
        p.add_argument("--first", type=int)
        p.add_argument("--limit", type=int, help="only the first N requests of the list")
        p.add_argument("--only-session")
        p.add_argument("--turn", type=int, help="only this turn")
        p.add_argument("--max-tokens", type=int, help="override max_tokens (the interference case)")
        p.add_argument("--pause", type=float, default=0.0)
        p.add_argument("--timeout", type=float, default=600.0)
    d = sub.add_parser("decode")
    d.add_argument("--out", required=True)
    d.add_argument("--phase", required=True)
    d.add_argument("--url", default="http://127.0.0.1:18080")
    d.add_argument("--tokens", type=int, default=256)
    d.add_argument("--tag", default="y")
    d.add_argument("--timeout", type=float, default=300.0)
    a = ap.parse_args()

    if a.cmd == "decode":
        body = {"model": "deepseek-v4.1-flash", "max_tokens": a.tokens, "seed": 7, "logprobs": True, "stream": True,
                "stream_options": {"include_usage": True}, "reasoning_effort": "high", "top_p": 0.95,
                "messages": [{"role": "user", "content": "Write a long, detailed essay about the history of mapmaking, "
                              "from clay tablets to satellite surveys. Cover at least ten distinct eras."}]}
        rec = stream(a.url, body, a.timeout)
        row = {"phase": a.phase, "workload": "decode", "session": a.tag, "turn": 0, "t_ms": rec["t_ms"], "n": rec["n"],
               "finish": rec["finish"]}
        row.update(summarize(rec))
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row[k] for k in ("workload", "session", "ttft_ms", "tok_s", "completion_tokens")}))
        return 0

    names = a.names.split(",")
    reqs = list(requests(a.workloads, names, a.first, a.only_session, a.turn))[:a.limit]
    if a.cmd == "dry-run":
        for v in reqs:
            b = v["body"]
            print("%s %s turn %d: %d messages, %d chars, max_tokens %s, seed %s" % (
                v["workload"], v["session"], v["turn"], len(b["messages"]), len(json.dumps(b)), b["max_tokens"], b["seed"]))
        print("%d requests" % len(reqs))
        return 0
    if not a.out:
        print("--out is required", file=sys.stderr)
        return 2
    failed = 0
    for v in reqs:
        row = {"phase": a.phase, "workload": v["workload"], "session": v["session"], "turn": v["turn"]}
        try:
            body = dict(v["body"], max_tokens=a.max_tokens or v["body"]["max_tokens"])
            rec = stream(a.url, body, a.timeout)
            row.update(summarize(rec))
            row.update({"t_ms": rec["t_ms"], "n": rec["n"], "finish": rec["finish"], "error": None})
        except Exception as e:  # a failed request is a record, the sweep goes on
            row["error"] = "%s: %s" % (type(e).__name__, e)
            failed += 1
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("%s %s %d: ttft %s ms, cached %s of %s%s" % (
            v["workload"], v["session"], v["turn"], row.get("ttft_ms") and round(row["ttft_ms"]), row.get("cached_tokens"),
            row.get("prompt_tokens"), " ERROR " + row["error"] if row["error"] else ""), flush=True)
        if a.pause:
            time.sleep(a.pause)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
