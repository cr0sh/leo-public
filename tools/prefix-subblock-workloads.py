#!/usr/bin/env python3
"""The scripted chat workloads of the sub-block prefix-reuse study: deterministic, stdlib only.

  tools/prefix-subblock-workloads.py gen DIR [--long]   writes DIR/<workload>.jsonl (and DIR/manifest.json)
  tools/prefix-subblock-workloads.py list               the workload names with a one-line description

Each output line is one request, in the order the client sends it (sessions of a workload may interleave):
  {"workload": ..., "session": ..., "turn": k, "body": <Chat Completions body>}
The bodies are thinking mode (`reasoning_effort: high`; the server forces temperature 1.0 and top_p >= 0.95) with a fixed
`seed`, `max_tokens` 384, logprobs and the usage chunk on. Assistant turns are SCRIPTED (the same text for every arm), so
the prompts are identical across arms whatever the model answers. The offline analysis
(`cargo test -p leo-rank --test prefix_reuse -- --ignored --nocapture`) renders these bodies through the server's chat
format with the real tokenizer; the live client (tools/prefix-subblock-client.py) sends them as they are.

Sizes are set in characters (CPT characters per token, an estimate: the analysis prints the measured token counts), so the
prompts are a little off the sizes named below; the generator is a pure function of its arguments and the seed.

Workloads:
  w1a      one session, 10 turns: system + documents (6K tokens), then +2.5K per turn, to about 31K
  w1a_rc   the same session with each earlier answer carried as `reasoning_content` too (the template drops it or not)
  w1b      one long session: 64K, then two turns of +2K and +3K (with --long also w1b190: 190K, +2K)
  w1c      two interleaved sessions of w1a's shape (different documents): eviction and supersede
  w2       agent trace: 12K system + tools, 14 steps of assistant tool call + tool result (0.5-6K), two sessions that
           share the system prompt (cross-session, mid-block reuse); reasoning_content on the tool-call messages
  w3a      1.5K shared system prompt, 12 independent queries of 100-300 tokens
  w3b      one 6-turn short conversation (every prompt under 4097 tokens)
  w5       interference: one session, 24K then +2K (the sweep decodes a stream beside each turn, max_tokens 8)
  w4       few-shot: eight solved arithmetic problems (about 449 tokens) shared by 20 prompts (secondary)
"""
import json
import os
import random
import sys

MODEL = "deepseek-v4.1-flash"
MAX_TOKENS = 384
CPT = 3.5  # characters per token of the prose below (measured: 3.5; the analysis prints the token counts)

WHO = ["the archivist", "a ferry pilot", "the river survey", "an old cartographer", "the harbor office",
       "a night clerk", "the lighthouse crew", "a visiting engineer", "the grain inspector", "a rope maker"]
DID = ["recorded", "measured", "corrected", "copied out", "argued about", "mislaid", "re-surveyed", "signed off on"]
WHAT = ["the tide table", "a depth sounding", "the bridge clearance", "a shipping manifest", "the storm log",
        "a boundary marker", "the canal ledger", "a lock schedule", "the freight tariff", "a flood gauge"]
TOPICS = ["tides", "traffic", "staffing", "weather", "tolls", "repairs", "disputes", "inventories"]


def prose(rng, chars, tag):
    """About `chars` characters of numbered, varied ledger sentences (never a repeated passage; `tag` names the document)."""
    out, n, k = [], 0, rng.randrange(1000)
    while n < chars:
        k += 1
        s = "[%s %d] On day %d at %02d:%02d, %s %s %s near mile marker %d; the margin note says %s.\n" % (
            tag, k, rng.randrange(1, 400), rng.randrange(24), rng.randrange(60), rng.choice(WHO), rng.choice(DID),
            rng.choice(WHAT), rng.randrange(1, 900), rng.choice(TOPICS))
        out.append(s)
        n += len(s)
    return "".join(out)[:chars]


def tok(n):
    return int(n * CPT)


def body(messages, seed, tools=None):
    b = {"model": MODEL, "messages": messages, "reasoning_effort": "high", "top_p": 0.95, "max_tokens": MAX_TOKENS,
         "seed": seed, "logprobs": True, "stream": True, "stream_options": {"include_usage": True}}
    if tools:
        b["tools"] = tools
    return b


def line(workload, session, turn, b):
    return {"workload": workload, "session": session, "turn": turn, "body": b}


def assistant(rng, k, with_reasoning):
    """A scripted answer: a reasoning text of about 300 tokens and a content of about 120."""
    m = {"role": "assistant", "content": "Answer %d. %s" % (k, prose(rng, tok(120), "ans%d" % k))}
    if with_reasoning:
        m["reasoning_content"] = "Thinking about turn %d. %s" % (k, prose(rng, tok(300), "thk%d" % k))
    return m


def growing_session(workload, session, seed, first, grow, turns, with_reasoning=False, chars=None):
    """System + documents of `first` tokens, then one user message of `grow` tokens per turn (`grow` may be a list)."""
    rng = random.Random(seed)
    sys_msg = {"role": "system", "content": "You answer questions about the ledger below.\n" + prose(rng, tok(first), session + "doc")}
    msgs = [sys_msg]
    for k in range(1, turns + 1):
        g = grow[k - 1] if isinstance(grow, list) else grow
        msgs.append({"role": "user", "content": "Turn %d. New pages:\n%s\nQuestion %d: what do these pages say about %s?" % (
            k, prose(rng, tok(g), "%sp%d" % (session, k)), k, rng.choice(TOPICS))})
        yield line(workload, session, k, body(list(msgs), seed * 1000 + k))
        msgs.append(assistant(rng, k, with_reasoning))


def w1a(with_reasoning=False):
    yield from growing_session("w1a_rc" if with_reasoning else "w1a", "s0", 12 if with_reasoning else 11,
                               6000, 2500, 10, with_reasoning)


def w1b(long):
    yield from growing_session("w1b", "s0", 21, 64000, [0, 2000, 3000], 3)
    if long:
        yield from growing_session("w1b190", "s0", 22, 190000, [0, 2000], 2)


def w5():
    yield from growing_session("w5", "s0", 71, 24000, [0, 2000], 2)


def w1c():
    a = list(growing_session("w1c", "s0", 31, 6000, 2500, 10))
    b = list(growing_session("w1c", "s1", 32, 6000, 2500, 10))
    for x, y in zip(a, b):
        yield x
        yield y


TOOLS = [{"type": "function", "function": {"name": name, "description": desc, "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "query": {"type": "string"}}, "required": ["path"]}}}
    for name, desc in [("read_file", "Read a file of the repository."), ("search", "Search the repository for a text."),
                       ("list_dir", "List a directory."), ("run_tests", "Run the tests of a package.")]]


def w2():
    sizes = [500, 1500, 3000, 800, 6000, 2000, 700, 4500, 1200, 2500, 900, 3500, 600, 5000]  # tool results, tokens
    shared_rng = random.Random(41)
    system = {"role": "system", "content": "You are a coding agent. Use the tools. Project notes:\n" + prose(shared_rng, tok(12000), "notes")}
    for sess, seed in (("s0", 42), ("s1", 43)):
        rng = random.Random(seed)
        msgs = [system, {"role": "user", "content": "Task %s: find where the %s are computed and fix the off-by-one. %s" % (
            sess, rng.choice(TOPICS), prose(rng, tok(200), sess + "task"))}]
        for k in range(1, 15):
            yield line("w2", sess, k, body(list(msgs), seed * 1000 + k, TOOLS))
            call_id = "call_%s_%d" % (sess, k)
            msgs.append({"role": "assistant", "content": None,
                         "reasoning_content": "Step %d. %s" % (k, prose(rng, tok(150), "r%d" % k)),
                         "tool_calls": [{"id": call_id, "type": "function", "function": {
                             "name": TOOLS[k % 4]["function"]["name"],
                             "arguments": json.dumps({"path": "src/mod%d/file%d.rs" % (k % 5, k), "query": "offset"})}}]})
            msgs.append({"role": "tool", "tool_call_id": call_id, "content": prose(rng, tok(sizes[k - 1]), "out%d" % k)})


def w3a():
    rng = random.Random(51)
    system = {"role": "system", "content": "You are a helpful assistant for a harbor office.\n" + prose(rng, tok(1500), "faq")}
    for k in range(1, 13):
        q = "Query %d: %s" % (k, prose(rng, tok(rng.randrange(100, 300)), "q%d" % k))
        yield line("w3a", "q%d" % k, 1, body([system, {"role": "user", "content": q}], 5100 + k))


def w3b():
    rng = random.Random(52)
    msgs = [{"role": "system", "content": "You are a helpful assistant."}]
    for k in range(1, 7):
        msgs.append({"role": "user", "content": "Message %d: %s" % (k, prose(rng, tok(rng.randrange(200, 500)), "m%d" % k))})
        yield line("w3b", "s0", k, body(list(msgs), 5200 + k))
        msgs.append(assistant(rng, k, False))


def w4():
    rng = random.Random(61)

    def problem(i):
        a, b, c = rng.randrange(3, 40), rng.randrange(2, 12), rng.randrange(2, 9)
        q = "Problem %d: A crew moves %d crates an hour for %d hours, then loses %d crates. How many crates remain?" % (i, a, b, c)
        return q, "Question: %s\nAnswer: %d * %d = %d, minus %d is %d. The answer is %d.\n\n" % (q, a, b, a * b, c, a * b - c, a * b - c)
    shots = "".join(problem(i)[1] for i in range(1, 9))
    for i in range(1, 21):
        q, _ = problem(100 + i)
        yield line("w4", "q%d" % i, 1, body([{"role": "user", "content": shots + "Question: %s\nAnswer:" % q}], 6100 + i))


WORKLOADS = {
    "w1a": lambda long: w1a(False), "w1a_rc": lambda long: w1a(True), "w1b": w1b, "w1c": lambda long: w1c(),
    "w2": lambda long: w2(), "w3a": lambda long: w3a(), "w3b": lambda long: w3b(), "w4": lambda long: w4(), "w5": lambda long: w5(),
}


def main(argv):
    if len(argv) >= 2 and argv[0] == "list":
        print(__doc__.split("Workloads:\n", 1)[1].rstrip())
        return 0
    if len(argv) >= 2 and argv[0] == "gen":
        out, long = argv[1], "--long" in argv[2:]
        os.makedirs(out, exist_ok=True)
        manifest = {}
        for name, make in WORKLOADS.items():
            lines = list(make(long))
            by_name = {}
            for ln in lines:
                by_name.setdefault(ln["workload"], []).append(ln)
            for wname, ls in by_name.items():
                with open(os.path.join(out, wname + ".jsonl"), "w") as f:
                    for ln in ls:
                        f.write(json.dumps(ln, ensure_ascii=False, separators=(",", ":")) + "\n")
                manifest[wname] = len(ls)
        with open(os.path.join(out, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=1, sort_keys=True)
        print(json.dumps(manifest, sort_keys=True))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
