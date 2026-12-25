#!/usr/bin/env python3
"""Natural-text client for the prefill memory sessions (tools/mem-session.sh): streaming `/v1/completions` requests
sampled at temperature 1.0, top_p 0.95 (the thinking-mode recipe), one JSON line per request on stdout:

  label, prompt_tokens (the server's `usage`), cached_tokens, completion_tokens, status, send_ms, first_ms (first
  token event), end_ms (unix ms, lining up with tools/mem-sample.py and `--mem-trace`), ttft_s, and for an error
  the server's message.

The prompt is natural text: the repository's own sources and docs, in a fixed order, cut to LEN tokens. With the
python `tokenizers` package and `--tokenizer tokenizer.json` the prompt is token ids of exactly LEN tokens; without
it the prompt is text of about LEN tokens (`--chars-per-token`, default 3.3, a code-and-prose estimate) and the
server's `usage.prompt_tokens` says what it was. A different TEXT_OFFSET is a different prompt (a prefix miss).

Requests, given as arguments `[LABEL=]SPEC`, run one after another; SPECs joined with `+` run at once (concurrent
mode):
  LEN                  a prompt of LEN tokens (`16k` = 16384, `128k` = 131072) from the start of the corpus
  LEN@OFFSET           the same length from another place of the corpus (a miss against the others)
  LEN@OFFSET:SUFFIX    the same text as LEN@OFFSET plus SUFFIX more tokens of the corpus (a prefix hit of the
                       earlier LEN@OFFSET request)
  LEN@OFFSET:SUFFIX@OTHER   the same prefix, then SUFFIX tokens from another place: a hit that shares no new text
  A+B                  concurrent: A and B at once

  tools/mem-client.py [--url U] [--tokenizer tokenizer.json] [--max-tokens 256] 40632@1 40632@2 40632@2:512 2k@3 40632@4+2k@5
"""
import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIRS = ["docs", "tools", "crates"]
CORPUS_CHARS = 4_000_000  # the first 4 MB of text: about 1.3M tokens, enough for 128K prompts at 5 offsets
CORPUS_SUFFIXES = {".md", ".rs", ".py", ".sh", ".toml"}


def corpus_text():
    """The repository's text files in sorted order, joined: more than 128K tokens of natural text."""
    files = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", *CORPUS_DIRS], capture_output=True, text=True, check=True
    ).stdout.split()
    parts = []
    for f in sorted(files):
        p = ROOT / f
        if p.suffix in CORPUS_SUFFIXES and p.is_file():
            parts.append(f"// {f}\n" + p.read_text(errors="replace"))
    return "\n".join(parts)


def tokens(s):
    s = s.lower()
    return int(s[:-1]) * 1024 if s.endswith("k") else int(s)


class Source:
    """Prompts of a given length from a given place of the corpus."""

    def __init__(self, tokenizer, chars_per_token, ids_cache=None):
        self.text = corpus_text()[:CORPUS_CHARS]
        self.cpt = chars_per_token
        self.tok = None
        if tokenizer:
            from tokenizers import Tokenizer  # the python package, when the host has it

            self.tok = Tokenizer.from_file(tokenizer)
            if ids_cache and Path(ids_cache).exists():
                self.ids = json.loads(Path(ids_cache).read_text())
            else:
                self.ids = self.tok.encode(self.text, add_special_tokens=False).ids
                if ids_cache:
                    Path(ids_cache).write_text(json.dumps(self.ids))

    def prompt(self, n, offset, extra=0):
        """`n` tokens (ids when a tokenizer is loaded, else text of about `n`), then `extra` more of the same text,
        starting `offset` * 150000 tokens' worth into the corpus."""
        total = n + extra
        if self.tok is not None:
            start = (offset * 150_000) % max(len(self.ids) - total, 1)
            return self.ids[start : start + total]
        chars = int(total * self.cpt)
        start = (offset * int(150_000 * self.cpt)) % max(len(self.text) - chars, 1)
        return self.text[start : start + chars]


def post(url, prompt, max_tokens, label, extra):
    body = {
        "model": "deepseek-v4.1-flash",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url + "/v1/completions", json.dumps(body).encode(), {"content-type": "application/json"}
    )
    t0 = time.time()
    out = {"label": label, "send_ms": int(t0 * 1000), **extra}
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            out["status"] = r.status
            for line in r:
                if not line.startswith(b"data: ") or b"[DONE]" in line:
                    continue
                ev = json.loads(line[6:])
                if ev.get("choices") and "first_ms" not in out and ev["choices"][0].get("text"):
                    out["first_ms"] = int(time.time() * 1000)
                    out["ttft_s"] = round(time.time() - t0, 3)
                if ev.get("usage"):
                    u = ev["usage"]
                    out["prompt_tokens"] = u.get("prompt_tokens")
                    out["completion_tokens"] = u.get("completion_tokens")
                    out["cached_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    except urllib.error.HTTPError as e:
        out["status"] = e.code
        try:
            out["error"] = json.loads(e.read().decode()).get("error", {}).get("message")
        except (ValueError, AttributeError):
            out["error"] = "unparsed"
        out["max_prompt_tokens_header"] = e.headers.get("X-Leo-Max-Prompt-Tokens")
    except Exception as e:  # a dropped connection: record it, go on
        out["status"] = 0
        out["error"] = repr(e)
    out["end_ms"] = int(time.time() * 1000)
    if "ttft_s" in out and out.get("completion_tokens", 0) > 1:
        out["decode_tok_s"] = round((out["completion_tokens"] - 1) / max((out["end_ms"] - out["first_ms"]) / 1000, 1e-3), 2)
    return out


def one(src, spec, a):
    """Sends one SPEC (see the top)."""
    label = None
    if "=" in spec:
        label, spec = spec.split("=", 1)
    head, _, suffix = spec.partition(":")
    n, _, offset = head.partition("@")
    suffix, _, other = suffix.partition("@")
    n, offset, suffix = tokens(n), int(offset or 0), tokens(suffix) if suffix else 0
    prompt = src.prompt(n, offset) + src.prompt(suffix, int(other)) if other else src.prompt(n, offset, suffix)
    label = label or spec
    return post(a.url, prompt, a.max_tokens, label, {"spec": spec, "want_tokens": n + suffix})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--tokenizer", help="tokenizer.json: exact lengths, needs the python `tokenizers` package")
    ap.add_argument("--ids-cache", help="a file to keep the tokenized corpus in (tokenizing takes a minute)")
    ap.add_argument("--chars-per-token", type=float, default=3.3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("requests", nargs="+", metavar="[LABEL=]SPEC[+SPEC...]")
    a = ap.parse_args()
    src = Source(a.tokenizer, a.chars_per_token, a.ids_cache)
    for group in a.requests:
        specs = group.split("+")
        results = [None] * len(specs)

        def run(i, s):
            results[i] = one(src, s, a)

        threads = [threading.Thread(target=run, args=(i, s)) for i, s in enumerate(specs)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for r in results:
            r["concurrent"] = len(specs)
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
