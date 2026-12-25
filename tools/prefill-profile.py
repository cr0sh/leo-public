#!/usr/bin/env python3
"""The served cold-prefill baseline: text the server has never seen, each beside a warm twin, with the Engram tables'
page residency on both Macs around every request.

  uv run --no-project --python 3.12 --with tokenizers==0.23.3 python \
      tools/prefill-profile.py workload --out F.jsonl            # the baseline's file; prints its sha256
  ... workload --group grid --without F.jsonl --set 'g1=8192:code*4,67584/16384:json*4' [--set ...] --out G.jsonl
  tools/prefill-profile.py plan --workload F.jsonl [--set 1] [--part a] [--cells ...]
  tools/prefill-profile.py run --workload F.jsonl --set 1 --part a --out CLIENT.jsonl [--cells ...] [--budget S]
  tools/prefill-profile.py report --launch RUN_DIR:CLIENT.jsonl [--launch ...] [--json OUT.json]
  tools/prefill-profile.py --self-test

**Text.** Tool output (code, compiler errors and test and file listings, search hits, JSON) and prose, from the crates
that LOCK_REV's Cargo.lock pins and the Rust DOCS toolchain's books. No piece of a file is used twice, a crate's source
serves one kind only, and a piece of whose 4-grams (the longest the Engram hashes) over 35 % occurred before is skipped;
each record keeps its sources and the shares of its 2-, 3- and 4-grams that did occur earlier in the file. For other
experiments GROUPS deals the sources (whole crates and book pages, modules of the Rust library and of a pinned CPython)
into disjoint pools. `--group` draws from one (there logs, JSON and search hits, which are scarcer, may repeat 50 %),
`--without` leaves out what an earlier file used, and each `--set NAME=[HIT/]ROWS:KIND*N,...` is one launch: N cold
prompts, or N suffixes after a hit at HIT tokens (a multiple of 128; on the grid if of 4,096). The sets of one file
share their warm-ups and contexts, whose text is therefore cold only once.

**Rows.** A prompt of n tokens prefills n - 1; the last one is the first decode input. The counts are exact: the chat
template is rendered here as deepseek-recipe renders it, and `run` stops at a prompt whose count the server disputes.
A `tool` or `turn` request continues a context that an earlier request of the same launch prefilled. It hits at the
last multiple of 128 before its own tokens, CONTEXTS[..], half a chunk off the 4,096 grid; the 128 rows before the hit
are replayed as a chunk of their own, then the suffix runs on the absolute grid. A lone text prefill is cut into slices
of 4 grid chunks: 32,768 cold rows and the 16,384-row suffix take two slices, everything else here one.

**Cold and warm.** The two requests of a pair differ in one 6-digit number (2 tokens): in the first line of a cold
prompt, or in the tool call just after the hit. So the twin misses the prefix cache for every measured row, while all
but the few n-grams that hold the number are the same Engram rows, now in the page cache. The ranks also keep the
peer's last rows in memory (RING_TOKENS), so a twin runs only after that many other rows where the plan allows it;
`since_cold` says how many there were.
"""

import argparse
import contextlib
import functools
import hashlib
import html.parser
import http.client
import io
import json
import os
import random
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

LOCK_REV = "e741302ba16d1466feeaa96495bc00cbad279c9a"
DOCS = "1.100.0"
BOOKS = ["book", "nomicon", "reference", "edition-guide", "embedded-book", "cargo", "rustc", "rustdoc", "style-guide"]
MORE_BOOKS = ["rust-by-example", "unstable-book", "error_codes"]  # for the groups, with the toolchain's library sources
# Bindings and tables (no natural text), and crates whose text a server for this model has likely read.
SKIP = re.compile(r"^windows|^winapi|-sys$|^libc$|^objc2|^linux-raw|^wasm|^unicode|^encoding|deepseek|^tokenizers$|^icu_")
CHUNK, UNIT = 4096, 128
# The ranks retain the peer's last rows in memory: 480 MB over two tables of 312-byte entries, filled by 12 rows per
# token and table (half of 24), so by 64,000 tokens of distinct rows; repeats within a chunk count once, hence more.
RING_TOKENS = 100_000
CONTEXTS = {"A": 67584, "B": 129024}
KINDS = ["log", "code", "json", "search"]
PYTHON = "3.14.10"  # uv's build: more code and search hits for the groups
GROUPS = {"grid": range(0, 40), "engram": range(40, 75), "tail": range(75, 87), "numerics": range(87, 100)}  # of 100 hash values
TOOL = dict(type="function", function=dict(
    name="shell", description="Run a shell command and return its output.",
    parameters=dict(type="object", properties=dict(cmd=dict(type="string")), required=["cmd"])))
ASK = {
    "log": "Find the entries that point at a real problem and say what to check first.",
    "code": "Review this code: name the invariants it relies on and any way to break them.",
    "json": "Describe the structure of this data and point out irregular entries.",
    "search": "Group these search hits by what they do and say which files to open.",
    "prose": "Summarize the argument and list the claims that need evidence.",
}
NONCE = "@@NONCE@@"


# ---- the prompt, as deepseek-recipe renders it (thinking, reasoning_effort high)

TOOLS_PROMPT = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{D} calls>" block like the following:

<{D} calls>
<{D} invoke name="$TOOL_NAME">
<{D} parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{D} parameter>
...
</{D} invoke>
<{D} invoke name="$TOOL_NAME2">
...
</{D} invoke>
</{D} calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {T}), you MUST output your complete reasoning inside {T}...{E} BEFORE any tool calls or final response.

Otherwise, output directly after {E} with tool calls or final response.

### Available Tool Schemas

"""
BOS, EOS, SYSTEM, USER, ASSISTANT = (
    "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜System｜>", "<｜User｜>", "<｜Assistant｜>")
THINK, END, DSML = "<think>", "</think>", "｜DSML｜"
MARK = "\x00"  # around a special token while a prompt is put together


def render(messages, tools):
    """The prompt as [plain, special, plain, special, ..., plain]. Covers what the workload uses: an optional first
    system message, then user, assistant (reasoning, one tool call) and tool messages."""
    s = lambda t: MARK + t + MARK
    out = [s(BOS), s(SYSTEM), "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"]
    if tools:
        assert messages[0]["role"] == "system"
        f = tools[0]["function"]
        schema = json.dumps({"name": f["name"], "description": f["description"], "parameters": f["parameters"]},
                            ensure_ascii=False)
        out += [messages[0]["content"], "\n\n", TOOLS_PROMPT.format(D=s(DSML), T=s(THINK), E=s(END)), schema,
                "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"]
        messages = messages[1:]
    for m in messages:
        if m["role"] == "user":
            out += [s(USER), m["content"]]
        elif m["role"] == "tool":
            out += [s(USER), "<tool_result>", m["content"], "</tool_result>"]
        else:
            cmd = json.loads(m["tool_calls"][0]["function"]["arguments"])["cmd"]
            d = s(DSML)
            out += [s(ASSISTANT), s(THINK), m["reasoning_content"], s(END), m["content"],
                    f'\n\n<{d} calls>\n<{d} invoke name="shell">\n<{d} parameter name="cmd" string="true">{cmd}'
                    f"</{d} parameter>\n</{d} invoke>\n</{d} calls>", s(EOS)]
    return "".join(out + [s(ASSISTANT), s(THINK)]).split(MARK)


class Tokens:
    """Plain text without the added vocabulary, special tokens by their spelling, as the server's PromptTokenizer."""

    def __init__(self, path):
        import tokenizers

        spec = json.loads(Path(path).read_text())
        self.special = {t["content"]: t["id"] for t in spec["added_tokens"]}
        spec["added_tokens"] = []
        self.tok = tokenizers.Tokenizer.from_str(json.dumps(spec))
        self.plain = functools.lru_cache(400)(lambda text: self.tok.encode(text, add_special_tokens=False).ids)

    def prompt(self, body):
        ids = []
        for i, part in enumerate(render(body["messages"], body.get("tools"))):
            ids += [self.special[part]] if i % 2 else self.plain(part)
        return ids


# ---- the corpus

class Text(html.parser.HTMLParser):
    """A book page's <main> as plain text."""

    def __init__(self):
        super().__init__()
        self.out, self.on = [], False

    def handle_starttag(self, tag, attrs):
        self.on |= tag == "main"
        if self.on and tag in ("p", "li", "pre", "h1", "h2", "h3", "h4", "tr", "br"):
            self.out.append("\n")

    def handle_endtag(self, tag):
        self.on &= tag != "main"

    def handle_data(self, data):
        if self.on:
            self.out.append(data)


def read(p):
    try:
        t = p.read_text()
    except (UnicodeDecodeError, OSError):
        return ""
    return "" if "\0" in t or MARK in t or NONCE in t else t.replace("\r\n", "\n")


def unit(source):
    """What a group owns as a whole: a crate, a book page, a module of the Rust library or of Python."""
    name = span(source)[0].split(" ")[-1]
    return name if name.startswith(("rust-docs-", "rust-src-", "cpython-")) else name.split("/")[0]


def span(source):
    """`name[a:b]` as (name, a, b)."""
    name, _, at = source.rpartition("[")
    return name, *map(int, at[:-1].split(":"))


def corpus(group=None):
    """{kind: [(source, text)]}, in a fixed order; each at most about 6,000 tokens. With a group: its units only."""
    git = subprocess.run(["git", "show", f"{LOCK_REV}:Cargo.lock"], check=True, capture_output=True, text=True).stdout
    home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    roots = sorted(home.glob("registry/src/index.crates.io-*"))
    crates = {}
    for name, version in re.findall(r'name = "(.*?)"\nversion = "(.*?)"\nsource = "registry', git):
        if not SKIP.search(name):
            crates.setdefault(name, f"{name}-{version}")  # one version of each
    docs = defaultdict(list)

    def add(kind, source, text, most=20000, parts=2):
        if group:  # small pieces, all of them: less is left over when a prompt is cut
            most, parts = 6000, 200
        for i in range(min(parts, len(text) // most + 1)):
            t = text[i * most: (i + 1) * most].strip("\n")
            if len(t) > 600:
                docs[kind].append((f"{source}[{i * most}:{i * most + len(t)}]", t))

    for name, crate in sorted(crates.items()):
        root = next((r / crate for r in roots if (r / crate).is_dir()), None)
        if root is None:
            raise SystemExit(f"{crate}: not unpacked under {home}/registry/src; run `cargo fetch --locked` in a checkout of {LOCK_REV[:7]}")
        use = ["code", "code", "search", "log"][hashlib.sha256(name.encode()).digest()[0] % 4]
        files = sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink())
        rel = {p: f"{crate}/{p.relative_to(root)}" for p in files}
        hits, tests, symbols = [], [], []
        for p in files:
            if p.suffix == ".rs":
                t = read(p)
                if use == "code":
                    add("code", rel[p], t)
                elif use == "search":
                    hits += [f"{rel[p]}:{n}:{x[:200]}" for n, x in enumerate(t.split("\n"), 1)
                             if re.search(r"\b(unsafe|panic!|assert|impl|return|match|TODO)\b", x)]
                else:
                    symbols += [json.dumps({"file": rel[p], "line": n, "name": m[1], "signature": x.strip()[:160]})
                                for n, x in enumerate(t.split("\n"), 1) if (m := re.search(r"\b(?:fn|struct|enum|trait|const) (\w+)", x))]
                if use == "log" or group:
                    mod = "::".join(p.relative_to(root).with_suffix("").parts)
                    tests += [f"test {mod}::{f} ... ok" for f in re.findall(r"#\[test\]\s+(?:#\[.*\]\s+)*fn (\w+)", t)]
            elif p.suffix == ".stderr":
                add("log", rel[p], read(p))
            elif p.suffix == ".json":
                add("json", rel[p], read(p), parts=8)
            elif p.suffix == ".md" and "CHANGELOG" not in p.name.upper():
                add("prose", rel[p], read(p))
            elif p.suffix == ".md":
                add("log", rel[p], read(p))
        add("search", f"grep {crate}", "\n".join(hits), parts=6)
        add("log", f"test {crate}", "\n".join([f"running {len(tests)} tests", *tests]), parts=6)
        add("json", f"symbols {crate}", "\n".join(symbols), parts=12)
        if use != "code" or group:
            add("log", f"list {crate}", "\n".join(f"{p.stat().st_size:>9} {rel[p]}" for p in files), parts=3)
    chain = Path.home() / f".rustup/toolchains/{DOCS}-aarch64-apple-darwin"
    share, library = chain / "share/doc/rust/html", chain / "lib/rustlib/src/rust/library"
    if not (share.is_dir() and library.is_dir()):
        raise SystemExit(f"{chain}: no docs or sources; run `rustup toolchain install {DOCS} --component rust-docs,rust-src`")
    for book in BOOKS + (MORE_BOOKS if group else []):
        for p in sorted((share / book).rglob("*.html")):
            if p.name in ("print.html", "toc.html", "404.html"):
                continue
            h = Text()
            h.feed(read(p))
            add("prose", f"rust-docs-{DOCS}/{p.relative_to(share)}", re.sub(r"\n\s*\n+", "\n\n", "".join(h.out)), parts=4)
    if group is None:
        return docs
    for p in sorted(p for p in library.rglob("*.rs") if not {"stdarch", "vendor", "target", "windows-sys"} & set(p.parts)):
        add("code", f"rust-src-{DOCS}/{p.relative_to(library)}", read(p))
    lib = Path.home() / f".local/share/uv/python/cpython-{PYTHON}-macos-aarch64-none/lib/python{PYTHON.rsplit('.', 1)[0]}"
    if not lib.is_dir():
        raise SystemExit(f"{lib}: missing; run `uv python install {PYTHON}`")
    for p in sorted(p for p in lib.rglob("*.py") if "site-packages" not in p.parts):
        name, t = f"cpython-{PYTHON}/{p.relative_to(lib)}", read(p)
        if hashlib.sha256(name.encode()).digest()[5] % 2:
            add("code", name, t)
            continue
        add("search", f"grep {name}", "\n".join(f"{name}:{n}:{x[:200]}" for n, x in enumerate(t.split("\n"), 1)
                                                if re.search(r"\b(def|class|return|raise|import|if)\b", x)))
    mine = lambda source: int.from_bytes(hashlib.sha256(unit(source).encode()).digest()[:4], "big") % 100 in GROUPS[group]
    return {k: [d for d in v if mine(d[0])] for k, v in docs.items()}


class Pool:
    """Hands out the corpus once, in a seeded order, without pieces of whose 4-grams more than `most[kind]` occurred before."""

    def __init__(self, docs, tok, most=()):
        self.tok, self.seen, self.skipped, self.most = tok, {2: set(), 3: set(), 4: set()}, 0, dict(most)
        self.docs = {}
        for k, v in sorted(docs.items()):
            self.docs[k] = sorted(v)
            random.Random(f"prefill-profile {k}").shuffle(self.docs[k])

    def drop(self, sent):
        """Takes every piece that overlaps one of an earlier file's records out of the corpus."""
        used = defaultdict(list)
        for name, a, b in (span(s) for r in sent for s in r["sources"]):
            used[name].append((a, b))
        free = lambda name, a, b: all(b <= x or a >= y for x, y in used[name])
        self.docs = {k: [d for d in v if free(*span(d[0]))] for k, v in self.docs.items()}

    def grams(self, ids):
        return {n: {hash(tuple(ids[i: i + n])) for i in range(len(ids) - n + 1)} for n in self.seen}

    def take(self, kind, tokens):
        """At least `tokens` tokens of whole pieces: [(source, text, ids, shares seen before)]."""
        out, have = [], 0
        while have < tokens:
            if not self.docs[kind]:
                raise SystemExit(f"the {kind} corpus is used up")
            source, text = self.docs[kind].pop()
            ids = self.tok.plain(text)
            grams = self.grams(ids)
            shares = {n: len(g & self.seen[n]) / max(1, len(g)) for n, g in grams.items()}
            if shares[4] > self.most.get(kind, 0.35):
                self.skipped += 1
                continue
            for n, g in grams.items():
                self.seen[n] |= g
            out.append((source, text, ids, shares))
            have += len(ids)
        return out


def heading(kind, source):
    name = source.split("[")[0]
    return {"code": f"==> {name} <==", "json": f"==> {name} <==", "search": f"$ {name}", "log": f"$ {name}"}.get(kind, f"[{name}]")


def fit(count, text, target):
    """The longest cut of `text` (with at most a few filler characters) for which count(cut) is exactly `target`."""
    lo, hi = 0, len(text)
    if count(text) < target:
        raise ValueError(f"the text is too short for {target} tokens")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if count(text[:mid]) <= target else (lo, mid)
    for cut in range(lo, max(0, lo - 60), -1):
        for fill in ("", "\n", ".", "\n.", " .", "\n\n.", "\n. ."):
            if count(text[:cut] + fill) == target:
                return text[:cut] + fill
    raise ValueError(f"no cut gives {target} tokens")


# ---- the workload

def body(rec, records, warm=False):
    own = json.loads(json.dumps(rec["messages"]).replace(NONCE, rec["nonces"][int(warm)]))
    if rec["context"]:
        ctx = body(records[rec["context"]], records)
        return dict(messages=ctx["messages"] + own, tools=ctx["tools"])
    return dict(messages=own, tools=[TOOL]) if rec["cell"].startswith("ctx") else dict(messages=own)


def call(i, cmd, thought):
    return dict(role="assistant", content="", reasoning_content=thought, tool_calls=[dict(
        id=f"call_{i}", type="function", function=dict(name="shell", arguments=json.dumps(dict(cmd=cmd))))])


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def layout():
    """[(set, part, cell, rows, kind, context)]. A part is one launch: about 0.4 M prefilled rows with the twins."""
    tools = lambda c: [(f"tool-8k-{c}", 8192, k, c) for k in KINDS] + [(f"tool-16k-{c}", 16384, k, c) for k in KINDS[:3]]
    parts = {
        "a": [("cold-32k", 32768, k, None) for k in ("code", "log", "prose")] + tools("A")
        + [("cold-128", 128, k, None) for k in ("prose", "code", "log", "json")],
        "b": [("cold-8k", 8192, k, None) for k in ("log", "code", "json", "search", "prose", "code")] + tools("B")
        + [("turn-2000", 2000, k, "B") for k in KINDS] + [("turn-500", 500, k, "B") for k in KINDS]
        + [("cold-512", 512, k, None) for k in ("prose", "code", "log", "json")],
    }
    out = [(s, p, *c) for s in ("1", "2", "3") for p, cells in parts.items() for c in cells]
    return out + [("trace", "t", "cold-8k", 8192, "log", None), ("trace", "t", "cold-32k", 32768, "code", None),
                  ("trace", "t", "tool-8k-B", 8192, "code", "B")]


def parse_set(text):
    """`NAME=[HIT/]ROWS:KIND*N,...` as layout()'s rows."""
    name, _, items = text.partition("=")
    out = []
    for item in items.split(","):
        m = re.fullmatch(r"(?:(\d+)/)?(\d+):(\w+)\*(\d+)", item.strip())
        if not m or m[3] not in ASK or not re.fullmatch(r"\w+", name) or m[1] and (int(m[1]) % UNIT or not int(m[1])):
            raise SystemExit(f"--set {text!r}: {item!r} is not [HIT/]ROWS:KIND*N with HIT a multiple of {UNIT}, KIND one of {', '.join(ASK)}")
        cell = f"tool-{m[2]}@{m[1]}" if m[1] else f"cold-{m[2]}"
        out += [(name, "", cell, int(m[2]), m[3], m[1] and int(m[1]))] * int(m[4])
    return out


def workload(tok, pool, plan, kinds=(*KINDS, "prose"), share=False, salt=""):
    """The records of `plan`. `kinds`: of a context's tool outputs. `share`: the sets reuse the first one's warm-ups and
    contexts. `salt`: of the nonces, so that two files of a group do not share them."""
    records, numbers = {}, random.Random(f"prefill-profile nonces{salt}")
    drawn, first = set(), {}

    def shared(make, rid, st, part, cell, *rest):
        """make(...) for the first set, its record under this set's names for the others."""
        if (old := first.get(cell)) is None:
            first[cell] = make(rid, st, part, cell, *rest)
        else:
            ctx = old["context"] and rid.replace("warmup-tool", "warmup-ctx")
            records[rid] = dict(old, id=rid, set=st, part=part, context=ctx)
        if not share:
            first.clear()

    def nonce():
        while (n := numbers.randrange(100000, 1000000)) in drawn:
            pass
        drawn.add(n)
        return str(n)

    def put(rid, st, part, cell, kind, context, hit, rows, make, supply, target=None):
        """One record: `make(text)` gives its messages; `rows` (not `target`, the prompt's tokens) are what it computes
        past `hit`."""
        rec = dict(id=rid, set=st, part=part, cell=cell, kind=kind, context=context, seed=31000 + len(records),
                   nonces=[nonce(), nonce()], messages=[], cached=hit, rows=rows, replay=UNIT if hit else 0)
        used = pool.take(kind, supply)
        text = "\n\n".join(f"{heading(kind, s)}\n{t}" for s, t, *_ in used)
        total = sum(len(ids) for _, _, ids, _ in used)
        seen = {str(n): round(sum(x[3][n] * len(x[2]) for x in used) / total, 3) for n in (2, 3, 4)}

        def count(t):
            return len(tok.prompt(body(dict(rec, messages=make(t)), records)))

        rec["messages"] = make(fit(count, text, target or hit + rows + 1))
        cold, warm = (tok.prompt(body(rec, records, w)) for w in (False, True))
        rec |= dict(prompt_tokens=len(cold), sources=[x[0] for x in used], seen=seen)
        if not cell.startswith(("ctx", "warmup-c")):
            diff = [i for i, (x, y) in enumerate(zip(cold, warm)) if x != y]
            assert len(cold) == len(warm) and hit <= diff[0] < hit + UNIT and len(diff) <= 2 and diff[-1] - diff[0] < 2, (rid, diff)
            rec["twin_differs_at"] = diff
        records[rid] = rec
        return rec

    def context(rid, st, part, cell, hit):
        """A conversation of tool calls whose prompt ends a few tokens past `hit`, so that a continuation hits there."""
        rng = random.Random(rid)
        n = nonce()
        msgs = [dict(role="system", content=f"Session {n}. You are a careful engineer working in a repository of vendored code."),
                dict(role="user", content="Survey the vendored sources. Read files, listings and logs step by step, then report.")]
        base, i, sources = list(msgs), 0, []
        size = lambda m: len(tok.prompt(dict(messages=m, tools=[TOOL])))
        while size(base) < hit - 20000:
            kind = kinds[i % len(kinds)]
            used = pool.take(kind, rng.choice([1500, 3000, 6000]))
            sources += [x[0] for x in used]
            base += [call(i, f"show {used[0][0].split('[')[0]}", f"Next I look at the {kind} output, step {i + 1}."),
                     dict(role="tool", tool_call_id=f"call_{i}", content="\n\n".join(x[1] for x in used))]
            i += 1
        rec = put(rid, st, part, cell, "code", None, 0, None, lambda t: base + [
            call(i, "show remaining", "One more file before the details."), dict(role="tool", tool_call_id=f"call_{i}", content=t)],
            24000, target=hit + 9)
        rec |= dict(rows=rec["prompt_tokens"] - 1, sources=sources + rec["sources"], hit=hit)
        return rec

    def suffix(rid, st, part, cell, rows, kind, ctx):
        c = records[ctx]
        make = lambda t: [call(9000, f"show out/{NONCE}.txt", "Now the full output."),
                          dict(role="tool", tool_call_id="call_9000", content=t)]
        rec = put(rid, st, part, cell, kind, ctx, c["hit"], rows, make, rows + 600)
        own = tok.prompt(body(rec, records))
        assert c["hit"] <= lcp(own, tok.prompt(body(c, records))) < c["hit"] + UNIT, rid
        return rec

    def alone(rid, st, part, cell, rows, kind):
        return put(rid, st, part, cell, kind, None, 0, rows,
            lambda t: [dict(role="user", content=f"Reference {NONCE}. {ASK[kind]}\n\n{t}")], rows + 600)

    for st, part in dict.fromkeys((s, p) for s, p, *_ in plan):
        tag = f"{st}{part}"
        shared(context, f"{tag}-warmup-ctx", st, part, "ctx-warmup", 6144)
        shared(suffix, f"{tag}-warmup-tool", st, part, "warmup-tool", 8192, "code", f"{tag}-warmup-ctx")
        shared(alone, f"{tag}-warmup-short", st, part, "warmup-short", 700, "prose")
        n = defaultdict(int)
        for s, p, cell, rows, kind, ctx in plan:
            if (s, p) != (st, part):
                continue
            if ctx and f"{tag}-ctx-{ctx}" not in records:
                shared(context, f"{tag}-ctx-{ctx}", st, part, f"ctx-{ctx}", CONTEXTS.get(ctx, ctx))
            rid = f"{tag}-{cell}-{n[cell]}"
            n[cell] += 1
            if ctx:
                suffix(rid, st, part, cell, rows, kind, f"{tag}-ctx-{ctx}")
            else:
                alone(rid, st, part, cell, rows, kind)
    return list(records.values())


# ---- the run

def config():
    """leo.toml's tables (strings, integers and numbers; no TOML parser on Python 3.9)."""
    path = os.environ.get("LEO_CONFIG") or Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "leo/leo.toml"
    out = {"": {}, "hosts": []}
    at = out[""]
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line == "[[hosts]]":
            at = {}
            out["hosts"].append(at)
        elif m := re.match(r"\[(\w+)\]", line):
            at = out.setdefault(m[1], {})
        elif m := re.match(r'(\w+)\s*=\s*(?:"([^"]*)"|([\d.]+))', line):
            at[m[1]] = m[2] if m[3] is None else float(m[3]) if "." in m[3] else int(m[3])
    return out


def tables(cfg):
    """The Engram files, relative to engram_dir, as config.json names them."""
    spec = json.loads((Path(cfg[""]["model_dir"]).expanduser() / "config.json").read_text())
    files = sorted({Path(t["weight_file"]).name for t in spec["omlx_deepseek_v41"]["engram_tables"].values()})
    return [f"{cfg['']['engram_dir']}/{f}" for f in files]


class Pages:
    """One engram-pages.py helper per rank's host, for the whole run: here on the lock host, by ssh on the other.
    `pids`: the rank processes, whose disk reads each snapshot samples too."""

    def __init__(self, cfg, pids):
        source = (Path(__file__).parent / "engram-pages.py").read_bytes()
        self.procs = {}
        for h in sorted(cfg["hosts"], key=lambda h: h["rank"]):
            args = ["engram-pages", "serve", "--pid", str(pids[h["rank"]]), *tables(cfg)]
            # Unbuffered reads until the whole source is in: what follows on stdin are the helper's own lines.
            boot = (f"import os,sys;sys.argv={args!r};b=b''\n"
                    f"while len(b)<{len(source)}: b+=os.read(0,{len(source)}-len(b))\nexec(compile(b,'engram-pages','exec'))")
            argv = ["python3", "-u", "-c", boot]
            if h["name"] != cfg[""]["lock_host"]:
                argv = ["ssh", "-o", "BatchMode=yes", h["ssh"], "exec " + " ".join(map(shlex.quote, argv))]
            p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            p.stdin.write(source)
            p.stdin.flush()
            self.procs[f"rank{h['rank']}"] = p

    def snap(self):
        for p in self.procs.values():
            p.stdin.write(b"snap\n")
            p.stdin.flush()
        out = {}
        for k, p in self.procs.items():
            line = p.stdout.readline()
            if not line:
                raise SystemExit(f"the page helper of {k} ended")
            out[k] = json.loads(line)
        return out

    def close(self):  # EOF ends a helper
        for p in self.procs.values():
            p.stdin.close()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.terminate()


def select(records, st, part, cells):
    recs = [r for r in records if r["set"] == st and part in (None, r["part"])]
    if len({r["part"] for r in recs}) != 1:
        raise SystemExit(f"set {st} has parts {sorted({r['part'] for r in recs})}: pick one with --part")
    names = {n for r in recs for n in (r["id"], r["cell"])}
    if cells and (bad := set(cells) - names):
        raise SystemExit(f"no such cell or id: {sorted(bad)} (of {sorted(names)})")
    keep = [r for r in recs if not cells or r["id"] in cells or r["cell"] in cells or "warmup" in r["cell"]]
    need = {r["context"] for r in keep}
    return [r for r in recs if r in keep or r["id"] in need]


def schedule(recs, twins=True):
    """[(record, "warmup" | "context" | "cold" | "warm", rows computed since its cold request)]: the warm-ups, then the
    cold requests in a seeded order (the trace set: as listed), a context just before its first use, and each twin in
    the same order once RING_TOKENS other rows separate it from its cold request, as long as enough twins stay back to
    separate the last cold request from its own; the rest of the twins last. `twins=False`: cold requests only."""
    by_id = {r["id"]: r for r in recs}
    cold = [r for r in recs if not r["cell"].startswith(("ctx", "warmup"))]
    if recs[0]["set"] != "trace":
        random.Random(f"prefill-profile order {recs[0]['set']}{recs[0]['part']}").shuffle(cold)
    out, pending, total, sent = [], [], 0, set()
    spare = sum(r["rows"] for r in cold) - cold[-1]["rows"] - RING_TOKENS if cold else 0

    def emit(r, temp, since=None):
        nonlocal total
        out.append((r, temp, since))
        total += r["rows"]

    def twin():
        r, at = pending.pop(0)
        emit(r, "warm", total - at)
        return r["rows"]

    for r in recs:
        if "warmup" in r["cell"]:
            emit(r, "warmup")
    for r in cold:
        c = by_id.get(r["context"])
        if c and c["id"] not in sent:
            sent.add(c["id"])
            emit(c, "context")
        emit(r, "cold")
        if twins:
            pending.append((r, total))
        while pending and total - pending[0][1] >= RING_TOKENS and pending[0][0]["rows"] <= spare:
            spare -= twin()
    while pending:
        twin()
    for r in recs:  # a context asked for alone
        if r["cell"].startswith("ctx") and "warmup" not in r["cell"] and r["id"] not in sent:
            emit(r, "context")
    return out


def send(url, rec, records, warm, cap):
    req = json.dumps(dict(
        body(rec, records, warm), model="deepseek-v4.1-flash", reasoning_effort="high", temperature=1.0, top_p=0.95,
        seed=rec["seed"], max_tokens=cap, stream=True, stream_options={"include_usage": True})).encode()
    u = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=120)
    stamps, usage, finish, rid, done = [], None, None, None, False
    at, t0 = time.time(), time.perf_counter_ns()
    try:
        conn.request("POST", "/v1/chat/completions", req, {"Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise SystemExit(f"{rec['id']}: HTTP {res.status}: {res.read()[:300]!r}")
        for line in iter(res.readline, b""):
            ts = time.perf_counter_ns()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            v = json.loads(data)
            if "error" in v:
                raise SystemExit(f"{rec['id']}: {v['error']}")
            rid, usage = v["id"], v.get("usage") or usage
            for c in v.get("choices", []):
                finish = c.get("finish_reason") or finish
                if any(c.get("delta", {}).get(k) for k in ("content", "reasoning_content")):
                    stamps.append((ts - t0) / 1e6)
    finally:
        conn.close()
    if not (done and usage and stamps):
        raise SystemExit(f"{rec['id']}: incomplete response")
    return dict(at=at, response_id=rid, finish=finish, usage=usage, stamps_ms=stamps)


def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def steps(a):
    records = load(a.workload)
    return {r["id"]: r for r in records}, schedule(select(records, a.set, a.part, a.cells.split(",") if a.cells else None), not a.cold_only)


def plan(a):
    _, todo = steps(a)
    for r, temp, since in todo:
        print(f"{r['id']:22} {temp:8} rows {r['rows']:6} cached {r['cached']:6} since cold {since if since is not None else '-'}")
    print(f"{len(todo)} requests, {sum(r['rows'] + r['replay'] for r, _, _ in todo)} prefilled rows")


def launch():
    """The running server: its run directory's name and the ranks' PIDs, from <state>/launch.json."""
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    v = json.loads((state / "leo/launch.json").read_text())
    if v["kind"] != "serve" or v["phase"] != "ready":
        raise SystemExit(f"no server is running: launch.json says {v['kind']} {v['phase']}")
    return Path(v["run_dir"]).name, {r["rank"]: r["pid"] for r in v["ranks"]}


def run(a):
    records, todo = steps(a)
    name, pids = launch()
    pages, t0, done = Pages(config(), pids), time.monotonic(), 0
    try:
        with open(a.out, "w") as f:
            def put(v):
                f.write(json.dumps(v) + "\n")
                f.flush()

            sha = hashlib.sha256(Path(a.workload).read_bytes()).hexdigest()
            put(dict(event="start", at=time.time(), run=name, workload_sha256=sha, set=a.set, part=todo[0][0]["part"], cap=a.cap,
                     planned=len(todo), pages=pages.snap()))
            for i, (r, temp, since) in enumerate(todo):
                # 2,000 rows/s is a planning figure, only to stop between requests rather than at the lease's end.
                if a.budget and time.monotonic() - t0 + r["rows"] / 2000 + 2 > a.budget:
                    print(f"stopped by --budget before request {i + 1} of {len(todo)}", file=sys.stderr)
                    break
                v = send(a.url, r, records, temp == "warm", a.cap)
                put(dict(event="request", step=i, id=r["id"], cell=r["cell"], kind=r["kind"], temp=temp, since_cold=since,
                         rows=r["rows"], replay=r["replay"], cached=r["cached"], prompt_tokens=r["prompt_tokens"], **v,
                         pages=pages.snap()))
                got = (v["usage"]["prompt_tokens"], (v["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))
                if got != (r["prompt_tokens"], r["cached"]):
                    raise SystemExit(f"{r['id']} ({temp}): prompt / cached tokens {got}, expected "
                                     f"{(r['prompt_tokens'], r['cached'])}")
                done += 1
            put(dict(event="end", at=time.time(), done=done, planned=len(todo), seconds=time.monotonic() - t0))
    finally:
        pages.close()
    print(f"{done} of {len(todo)} requests in {time.monotonic() - t0:.0f} s")


# ---- the report

def clickhouse(cfg, sql):
    o = cfg["observability"]
    path = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "leo/clickhouse-password"
    key = os.environ.get("LEO_CLICKHOUSE_PASSWORD") or path.read_text().splitlines()[0]
    req = urllib.request.Request(o["clickhouse_url"], sql.encode(), {
        "X-ClickHouse-User": o.get("clickhouse_user", "default"), "X-ClickHouse-Key": key})
    return [json.loads(x) for x in urllib.request.urlopen(req, timeout=30).read().splitlines()]


def spans(jaeger, request_id, lo, hi):
    """{rank: [(name, start ms, end ms, attributes)]} of one request's traces, each rank on its own clock."""
    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    q = {"query.service_name": "leo-rank", "query.start_time_min": iso(lo), "query.start_time_max": iso(hi),
         "query.num_traces": "20"}
    raw = urllib.request.urlopen(f"{jaeger}/api/v3/traces?{urllib.parse.urlencode(q)}", timeout=30).read()
    value = lambda v: next(iter(v["value"].values()))
    by_trace, owner = defaultdict(list), {}
    for line in raw.splitlines():
        for rs in json.loads(line)["result"]["resourceSpans"]:
            rank = int({x["key"]: value(x) for x in rs["resource"]["attributes"]}["leo.rank"])
            for s in (s for ss in rs["scopeSpans"] for s in ss["spans"]):
                attrs = {x["key"]: value(x) for x in s.get("attributes", [])}
                if attrs.get("request_id") == request_id:
                    owner[s["traceId"]] = rank
                by_trace[s["traceId"]].append((s["name"], int(s["startTimeUnixNano"]) / 1e6, int(s["endTimeUnixNano"]) / 1e6, attrs))
    return {rank: sorted(by_trace[t], key=lambda s: s[1]) for t, rank in owner.items()}


def rank_view(sp):
    """One rank's prefill from its spans."""
    named = lambda n: [s for s in sp if s[0] == n]
    fill, chunks = named("prefill"), named("prefill.chunk")
    if not fill or not chunks:
        raise ValueError("no prefill spans")
    t0, out, last = fill[0][1], [], None
    for _, a, b, at in sorted(chunks, key=lambda s: int(s[3]["ctx_start"])):
        out.append(dict(ctx_start=int(at["ctx_start"]), rows=int(at["rows"]), start_ms=a - t0, end_ms=b - t0, wall_ms=b - a,
                        since_last_end_ms=b - (t0 if last is None else last)))
        last = b
    restore = named("prefix.restore")
    return dict(prefill_ms=fill[-1][2] - t0, slices=[dict(rows=int(s[3]["rows"]), ms=s[2] - s[1]) for s in fill], chunks=out,
                restore_ms=sum(s[2] - s[1] for s in restore))


def company(ours, joined, logged):
    """{number: concurrency} of the other requests that may have run beside or between the client's (`ours`, numbers).
    `joined`: per request row, the size of the set the request joined, itself included (0: refused, it never ran).
    `logged`: the numbers in the ranks' prefix.jsonl; one without a row ran too, beside what is unknown (None). After the
    client's last request one that joined an empty set is no company: a later client's, or our own that failed, since
    `run` stops there and records complete requests only."""
    ran = dict.fromkeys(logged) | {n: c for n, c in joined.items() if c}
    return {n: c for n, c in sorted(ran.items()) if ours and n not in ours and n > min(ours) and (n < max(ours) or c != 1)}


def join(run_dir, client, rows_of, spans_of):
    """The launch's requests; `rows_of(run)` gives rank 0's request rows, `spans_of(request_id, record)` the spans by rank.
    Raises when a count is not the intended one, a rank is missing or the client was not alone."""
    recs, run = load(client), Path(run_dir).name
    if recs[0]["run"] != run:
        raise ValueError(f"{client} is of run {recs[0]['run']}, not {run}")
    prefix = [{r["id"]: r for r in load(Path(run_dir) / f"rank{k}" / "prefix.jsonl")} for k in (0, 1)]
    rows = {int(r["request_id"].rsplit("/", 1)[1]): r for r in rows_of(run) if r["request_id"]}  # none: refused unnumbered
    number = lambda r: int(r["response_id"].rsplit("-", 1)[1])
    ours = {number(r) for r in recs if r["event"] == "request"}
    if others := company(ours, {n: r["concurrency"] for n, r in rows.items()}, prefix[0].keys() | prefix[1].keys()):
        raise ValueError(f"{run}: not alone: the client's requests are {min(ours)} to {max(ours)}, others with their concurrency "
                         f"(None: no row) {others}")
    out, before = [], recs[0]["pages"]
    for r in recs[1:]:
        if r["event"] != "request":
            continue
        n = number(r)
        row, sp = rows[n], spans_of(f"{run}/{n}", r)
        want = (r["prompt_tokens"], r["cached"], r["rows"] + r["replay"] + 1)
        got = (row["prompt_tokens"], row["cached_tokens"], row["computed_tokens"])
        if want != got or r["usage"]["prompt_tokens"] != want[0]:
            raise ValueError(f"{run}: {r['id']}: prompt / cached / computed tokens {got}, expected {want}")
        if row["concurrency"] != 1 or row["throttle"] != "none" or sorted(sp) != [0, 1]:
            raise ValueError(f"{run}: {r['id']}: concurrency {row['concurrency']}, throttle {row['throttle']}, ranks {sorted(sp)}")
        ranks = [dict(rank_view(sp[k]), prefix=prefix[k][n]) for k in (0, 1)]
        for v in ranks:  # also when a span is not in Jaeger (yet): a missing one would shorten the interval it ends
            computed = [sum(x["rows"] for x in v[k]) for k in ("chunks", "slices")]
            if computed != [r["rows"] + r["replay"]] * 2 or v["prefix"]["agreed"] != r["cached"] or r["cached"] and not v["restore_ms"]:
                raise ValueError(f"{run}: {r['id']}: rows of the chunk and slice spans {computed}, restore {v['restore_ms']} ms, "
                                 f"agreed {v['prefix']['agreed']}")
        parts = {k: row[k] for k in ("encode_ms", "queue_ms", "prefill_ms", "first_step_ms", "ttft_ms")}
        parts["restore_ms"] = ranks[0]["restore_ms"]
        parts["rest_ms"] = row["ttft_ms"] - sum(parts[k] for k in ("encode_ms", "queue_ms", "restore_ms", "prefill_ms", "first_step_ms"))
        page = {k: dict(read_bytes=v["io"]["read_bytes"] - before[k]["io"]["read_bytes"], new=sum(t["new"] for t in v["tables"]), gone=sum(t["gone"] for t in v["tables"]),
                        resident_before=sum(t["resident"] for t in before[k]["tables"]), pageins=v["vm"]["pageins"] - before[k]["vm"]["pageins"],
                        free=v["vm"]["free"], file_backed=v["vm"]["file_backed"]) for k, v in r["pages"].items()}
        before = r["pages"]
        out.append({k: r[k] for k in ("step", "id", "cell", "kind", "temp", "since_cold", "rows", "replay", "cached", "prompt_tokens")}
                   | dict(launch=run, client_ttft_ms=r["stamps_ms"][0], parts=parts, ranks=ranks, pages=page))
    return out


def spread(xs, form="{:.0f}"):
    f = lambda x: form.format(x)
    return f(xs[0]) if len(xs) == 1 else f"{f(statistics.median(xs))} [{f(min(xs))}, {f(max(xs))}]"


def report(a):
    cfg = config()
    rows_of = lambda run: clickhouse(cfg, f"SELECT * FROM leo.requests FINAL WHERE run = '{run}' FORMAT JSONEachRow")
    spans_of = lambda request_id, r: spans(a.jaeger, request_id, r["at"] - 1, r["at"] + r["stamps_ms"][-1] / 1e3 + 1)
    reqs = [r for x in a.launch for r in join(*x.rsplit(":", 1), rows_of, spans_of)]
    if a.json:
        Path(a.json).write_text(json.dumps(reqs) + "\n")
    print_report([r for r in reqs if r["temp"] != "warmup"])


def print_report(reqs):
    cells = defaultdict(list)
    for r in sorted(reqs, key=lambda r: (r["cell"], ["context", "cold", "warm"].index(r["temp"]))):
        cells[r["cell"], r["temp"]].append(r)

    def table(title, head, line):
        print(f"\n{title}\n\n| cell | pages | n | {' | '.join(head)} |\n|---|---|---:|{'---:|' * len(head)}")
        for (cell, temp), v in cells.items():
            print(f"| {cell} | {temp} | {len(v)} | {' | '.join(line(v))} |")

    print("Medians [min, max] over requests of all launches; a cell with n < 4 is descriptive only.")
    table("End to end (ms)", ["rows + replay", "cached", "prefill rank 0", "prefill rank 1", "rows/s", "TTFT, client",
                              "read MB rank 0", "read MB rank 1", "read kB per row, both", "new pages rank 0", "new pages rank 1"], lambda v: [
        f"{v[0]['rows']} + {v[0]['replay']}", str(v[0]["cached"]), spread([r["parts"]["prefill_ms"] for r in v]),
        spread([r["ranks"][1]["prefill_ms"] for r in v]), spread([1e3 * r["rows"] / r["parts"]["prefill_ms"] for r in v]),
        spread([r["client_ttft_ms"] for r in v]), *(spread([r["pages"][k]["read_bytes"] / 1e6 for r in v]) for k in ("rank0", "rank1")),
        spread([sum(p["read_bytes"] for p in r["pages"].values()) / 1e3 / r["rows"] for r in v], "{:.1f}"),
        *(spread([r["pages"][k]["new"] for r in v]) for k in ("rank0", "rank1"))])
    names = ["encode_ms", "queue_ms", "restore_ms", "prefill_ms", "first_step_ms", "rest_ms", "ttft_ms"]
    table("What the server's TTFT holds (rank 0, ms)", [n[:-3] for n in names] + ["vote", "restore rank 1", "client - server"], lambda v: [
        *(spread([r["parts"][n] for r in v], "{:.1f}") for n in names), spread([r["ranks"][0]["prefix"]["vote_ms"] for r in v], "{:.1f}"),
        spread([r["ranks"][1]["restore_ms"] for r in v], "{:.1f}"), spread([r["client_ttft_ms"] - r["parts"]["ttft_ms"] for r in v], "{:.1f}")])
    print("\nChunks by position (ms): wall, first submit to drain (two chunks overlap), and the time since the chunk before drained\n")
    print("| cell | pages | chunk | start - hit | rows | wall rank 0 | since rank 0 | since rank 1 |\n|---|---|---:|---:|---:|---:|---:|---:|")
    for (cell, temp), v in cells.items():
        for i, c in enumerate(v[0]["ranks"][0]["chunks"]):
            col = lambda k, f: spread([r["ranks"][k]["chunks"][i][f] for r in v])
            print(f"| {cell} | {temp} | {i} | {c['ctx_start'] - v[0]['cached']} | {c['rows']} | {col(0, 'wall_ms')} | "
                  f"{col(0, 'since_last_end_ms')} | {col(1, 'since_last_end_ms')} |")
    print("\nPairs: prefill rank 0, cold - warm (ms)\n\n| cell | n | median | each |\n|---|---:|---:|---|")
    warm = {(r["launch"], r["id"]): r for r in reqs if r["temp"] == "warm"}
    for (cell, temp), v in cells.items():
        d = [r["parts"]["prefill_ms"] - warm[r["launch"], r["id"]]["parts"]["prefill_ms"] for r in v
             if temp == "cold" and (r["launch"], r["id"]) in warm]
        if d:
            print(f"| {cell} | {len(d)} | {statistics.median(d):.0f} | {', '.join(f'{x:.0f}' for x in d)} |")


def self_test():
    msgs = [dict(role="system", content="S"), dict(role="user", content="q"), call(1, "ls", "r"), dict(role="tool", tool_call_id="call_1", content="out")]
    parts = render(msgs, [TOOL])
    assert parts[1:6:2] == [BOS, SYSTEM, DSML] and "".join(parts).endswith(
        "<｜User｜>q<｜Assistant｜><think>r</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"shell\">\n<｜DSML｜ parameter "
        "name=\"cmd\" string=\"true\">ls</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>"
        "<｜User｜><tool_result>out</tool_result><｜Assistant｜><think>")
    assert unit("grep a-1.0[0:9]") == unit("a-1.0/src/x.rs[0:9]") == "a-1.0" and unit("grep cpython-3/a/b.py[0:9]") == "cpython-3/a/b.py"
    assert sorted(x for g in GROUPS.values() for x in g) == list(range(100))
    assert parse_set("s=512:log*2,67584/8192:code*1") == [("s", "", "cold-512", 512, "log", None)] * 2 + [("s", "", "tool-8192@67584", 8192, "code", 67584)]
    assert fit(lambda t: len(t.split()), "a b c d e", 3) in ("a b c", "a b c ") and lcp([1, 2, 3], [1, 2, 4]) == 2

    rec = lambda i, cell, rows, ctx=None: dict(
        id=i, set="1", part="a", cell=cell, kind="log", context=ctx, rows=rows, cached=CHUNK if ctx else 0, replay=UNIT if ctx else 0,
        nonces=["1", "2"], seed=1, prompt_tokens=rows + 1 + (CHUNK if ctx else 0), messages=[dict(role="user", content=NONCE)])
    recs = [rec("w", "warmup-short", 9), rec("c", "ctx-A", 5000), rec("t0", "tool", 60000, "c"), rec("t1", "tool", 60000, "c"), rec("x", "cold", 60000)]
    s = schedule(recs)
    temps = {r["id"]: [t for q, t, _ in s if q is r] for r in recs}
    assert temps == {"w": ["warmup"], "c": ["context"], "t0": ["cold", "warm"], "t1": ["cold", "warm"], "x": ["cold", "warm"]}
    order = [r["id"] for r, _, _ in s]
    assert order.index("c") < min(order.index("t0"), order.index("t1")) and all(n >= RING_TOKENS for _, t, n in s if t == "warm")
    assert not [1 for _, t, _ in schedule(recs, twins=False) if t == "warm"]
    s = schedule([rec(str(i), "cold", 20000) for i in range(9)])
    assert [t for _, t, _ in s][5:10] == ["cold", *["warm"] * 3, "cold"] and all(n >= RING_TOKENS for _, t, n in s if t == "warm")
    assert [r["id"] for r in select(recs, "1", None, ["t1"])] == ["w", "c", "t1"]
    assert body(recs[4], {}, True)["messages"][0]["content"] == "2"

    with tempfile.TemporaryDirectory() as d:
        run = Path(d) / "run"
        for k in (0, 1):
            (run / f"rank{k}").mkdir(parents=True)
            (run / f"rank{k}" / "prefix.jsonl").write_text(json.dumps(dict(id=1, agreed=CHUNK, vote_ms=1)) + "\n")
        snap = lambda n: {f"rank{k}": dict(tables=[dict(new=n, gone=0, resident=n)], io=dict(read_bytes=n), vm=dict(pageins=n, free=1, file_backed=1)) for k in (0, 1)}
        r = recs[2] | dict(rows=5000, prompt_tokens=9097)
        client = Path(d) / "c.jsonl"
        client.write_text("".join(json.dumps(x) + "\n" for x in (dict(event="start", run="run", pages=snap(0)), dict(
            {k: v for k, v in r.items() if k != "messages"}, event="request", step=0, temp="cold", since_cold=None, response_id="chatcmpl-1",
            stamps_ms=[1300, 1400], usage=dict(prompt_tokens=9097), pages=snap(7)))))
        row = dict(request_id="run/1", prompt_tokens=9097, cached_tokens=CHUNK, computed_tokens=5129, concurrency=1, throttle="none", encode_ms=10, queue_ms=1,
                   prefill_ms=1000, first_step_ms=30, ttft_ms=1050)
        c = lambda at, n, a, b: ("prefill.chunk", a, b, dict(ctx_start=str(at), rows=str(n)))
        sp = [("prefix.restore", 0, 5, {}), ("prefill", 6, 1006, dict(rows="5128")), c(3968, 128, 6, 106), c(4096, 4096, 7, 806), c(8192, 904, 107, 1006)]
        got = join(run, client, lambda _: [row, dict(request_id="", concurrency=0)], lambda *_: {0: sp, 1: sp})
        assert got[0]["parts"]["rest_ms"] == 4 and got[0]["pages"]["rank1"]["new"] == 7
        assert [x["since_last_end_ms"] for x in got[0]["ranks"][1]["chunks"]] == [100, 700, 200]
        with contextlib.redirect_stdout(io.StringIO()) as text:
            print_report(got + [dict(got[0], temp="warm")])
        assert "| tool | 1 | 0 | 0 |" in text.getvalue(), text.getvalue()
        late = [s for s in sp if s[0] != "prefill"] + [("prefill", 6, 806, dict(rows="4224"))]
        for bad, spans_ in ((dict(row, cached_tokens=0), sp), (dict(row, computed_tokens=5128), sp), (dict(row, concurrency=2), sp),
                            (row, late), (row, sp[1:])):
            try:
                join(run, client, lambda _: [bad], lambda *_: {0: sp, 1: spans_})
            except ValueError:
                continue
            raise AssertionError(f"accepted {bad}, {spans_}")

        try:
            join(run, client, lambda _: [row, dict(request_id="run/2", concurrency=2)], lambda *_: {0: sp, 1: sp})
        except ValueError as e:
            assert "not alone" in str(e), e
        else:
            raise AssertionError("accepted company")
    assert company({9, 11}, {9: 1, 10: 2, 11: 1}, {9, 10, 11}) == {10: 2}  # during a request
    assert company({9, 11}, {9: 1, 10: 1, 11: 1}, {9, 10, 11}) == {10: 1}  # between two
    assert company({9, 10}, {9: 1, 10: 1, 11: 2}, {9, 10}) == {11: 2}  # joined the last one
    assert company({9, 10}, {9: 1, 10: 1}, {9, 10, 11}) == {11: None}  # its row is missing
    assert not company({9, 11}, {9: 1, 10: 0, 11: 1, 12: 0}, {9, 11})  # refused
    assert not company({9, 10}, {2: 1, 9: 1, 10: 1, 11: 1, 100: 1}, {2, 9, 10, 11, 100})  # before, and after one at a time
    print("self-test ok")


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("workload")
    p.add_argument("--out", required=True)
    p.add_argument("--group", choices=GROUPS, help="draw from this disjoint pool of sources; needs --set")
    p.add_argument("--set", action="append", default=[], metavar="NAME=[HIT/]ROWS:KIND*N,...")
    p.add_argument("--without", action="append", default=[], metavar="F.jsonl", help="use no source piece of this file")
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--workload", required=True)
        p.add_argument("--set", default="1")
        p.add_argument("--part")
        p.add_argument("--cells", help="cells or record ids, comma-separated; warm-ups and contexts come along")
        p.add_argument("--cold-only", action="store_true", help="leave the warm twins out")
    p.add_argument("--out", required=True)
    p.add_argument("--url", default=f"http://localhost:{config()['ports']['http'] if sys.argv[1:2] == ['run'] else 0}")
    p.add_argument("--cap", type=int, default=16)
    p.add_argument("--budget", type=float, help="stop between requests rather than pass this many seconds")
    p = sub.add_parser("report")
    p.add_argument("--launch", action="append", required=True, metavar="RUN_DIR:CLIENT.jsonl")
    p.add_argument("--json", help="write every request's joined values here")
    p.add_argument("--jaeger", default="http://127.0.0.1:16686")
    a = ap.parse_args()
    if a.cmd == "workload":
        tok = Tokens(Path(config()[""]["model_dir"]).expanduser() / "tokenizer.json")
        if bool(a.group) != bool(a.set):
            raise SystemExit("--group and --set go together")
        pool = Pool(corpus(a.group), tok, dict.fromkeys(("log", "json", "search"), 0.5) if a.group else ())
        pool.drop([r for f in a.without for r in load(f)])
        if a.group:
            plan_of = [x for s in a.set for x in parse_set(s)]
            recs = workload(tok, pool, plan_of, ("code",), True, f" {a.group} {a.set} {len(a.without)}")
        else:
            recs = workload(tok, pool, layout())
        data = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in recs)
        Path(a.out).write_text(data)
        print(f"{len(recs)} records, {pool.skipped} repetitive pieces skipped, sha256 {hashlib.sha256(data.encode()).hexdigest()}; "
              f"left, thousand characters before that filter: { {k: sum(len(t) for _, t in v) // 1000 for k, v in pool.docs.items()} }")
    else:
        {"plan": plan, "run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
