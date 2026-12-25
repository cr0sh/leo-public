#!/usr/bin/env python3
"""Stream the power calibration's alternating load or deterministic exactness probe against Leo
(tools/power-sweep.sh)."""

import argparse
import json
import os
from pathlib import Path
import secrets
import signal
import struct
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# Leo's data dir (crates/leo-paths): ${XDG_DATA_HOME:-~/.local/share}/leo, the XDG variable only when absolute.
_XDG_DATA = os.environ.get("XDG_DATA_HOME", "")
DATA = (Path(_XDG_DATA) if os.path.isabs(_XDG_DATA) else Path.home() / ".local/share") / "leo"

MODEL = "deepseek-v4.1-flash"
PREFILL = 16 * 1024
DECODE = 2048
MIXES = {"alternating": None, "prefill-heavy": 0.8, "decode-heavy": 0.2}
# Raw completion, seeded with the start of a continuation that is much longer than our limit.
DECODE_PROMPT = (
    "<｜begin▁of▁sentence｜><｜User｜>List the integers from 1 through 10000, one per line. "
    "Write every number out as decimal digits; do not use ellipses or skip any numbers. "
    "Return only the list.<｜Assistant｜></think>1\n2\n3\n4\n5\n"
)


class EndOfPhase(Exception):
    pass


def end_phase(_sig, _frame):
    raise EndOfPhase


def emit(record):
    print(json.dumps(record, allow_nan=False), flush=True)


def prompt(n, salt):
    # Synthetic token ids: in vocabulary, no special tokens.
    return [1000 + (i * 7919 + salt * 104729) % 100000 for i in range(n)]


def stream(url, input_prompt, limit, *, keep_tokens=False, temperature=0, seed=None):
    body = {
        "model": MODEL,
        "prompt": input_prompt,
        "max_tokens": limit,
        "temperature": temperature,
        "logprobs": 1,  # Per-token stamps, even when UTF-8 splits cause a frame to batch tokens.
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if seed is not None:
        body["seed"] = seed
    req = Request(url.rstrip("/") + "/v1/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    stamps, tokens, texts = [], [], []
    finish = usage = first = None
    sent, start = time.time(), time.monotonic()
    with urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            at = time.monotonic()
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise ValueError(f"server error: {event['error']}")
            if event.get("usage") is not None:
                usage = event["usage"]
            for choice in event["choices"]:
                if choice["finish_reason"] is not None:
                    finish = choice["finish_reason"]
                lp = choice["logprobs"] or {}
                names = lp.get("tokens", ())
                probs = lp.get("token_logprobs", ())
                if len(names) != len(probs):
                    raise ValueError("completion tokens and logprobs have different lengths")
                pairs = list(zip(names, probs))
                stamps.extend([at] * len(pairs))
                if first is None and (pairs or choice["text"]):
                    first = at
                if keep_tokens:
                    texts.append(choice["text"])
                    tokens.extend((token, struct.pack(">f", prob).hex()) for token, prob in pairs)
        else:
            raise ValueError("SSE ended before [DONE]")
    if finish not in ("length", "stop") or usage is None:
        raise ValueError(f"incomplete generation: finish={finish}, usage={usage}")
    if usage["prompt_tokens_details"]["cached_tokens"] != 0:
        raise ValueError("a prefix-cache hit would invalidate this run")
    if isinstance(input_prompt, list) and usage["prompt_tokens"] != len(input_prompt):
        raise ValueError(f"expected {len(input_prompt)} prompt tokens, got {usage['prompt_tokens']}")
    if usage["completion_tokens"] != len(stamps) or not stamps or first is None:
        raise ValueError(f"expected one stamp per generated token, got {len(stamps)} for {usage}")
    if keep_tokens:
        # The completions API exposes token strings, not internal numeric ids.
        return {"text": "".join(texts), "token_logprob_bits": tokens, "finish": finish}
    span = stamps[-1] - stamps[0]
    return {
        "sent": sent, "end": time.time(), "wall_s": time.monotonic() - start, "ttft_s": first - start,
        "decode_tok_s": (len(stamps) - 1) / span if span > 0 else None,
        "tokens": len(stamps), "finish": finish,
    }


def probe(url, workloads):
    with workloads.open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("set") == "humaneval" and row.get("ids"):
                code = row["ids"]
                break
        else:
            raise ValueError(f"no HumanEval prompt in {workloads}")
    emit({
        "greedy_16k": stream(url, prompt(PREFILL, 0), 64, keep_tokens=True),
        "greedy_code": stream(url, code, 256, keep_tokens=True),
        "sampled_code": stream(url, code, 256, keep_tokens=True, temperature=0.6, seed=1234),
    })


def load(url, minutes, mix):
    if not 0 < minutes <= 60:
        raise ValueError("minutes must be in (0, 60]")
    salt = secrets.randbelow(100000)
    signal.signal(signal.SIGALRM, end_phase)
    start, deadline = time.time(), time.monotonic() + minutes * 60
    emit({"event": "start", "t": start, "mix": mix})
    share = MIXES[mix]
    spent = [0.0, 0.0]  # Completed prefill and decode request wall time, not request counts.
    side = 0
    while (remaining := deadline - time.monotonic()) > 0:
        if share is not None:
            side = int(sum(spent) > 0 and spent[0] >= share * sum(spent))
        event = "decode" if side else "prefill"
        try:
            signal.setitimer(signal.ITIMER_REAL, remaining)
            if side:
                result = stream(url, DECODE_PROMPT, DECODE)
            else:
                result = stream(url, prompt(PREFILL, salt), 1)
                salt += 1
        except EndOfPhase:
            break  # Cancel the straddling request instead of counting a partial sample.
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        emit({"event": event, **result})
        spent[side] += result["wall_s"]
        side ^= 1
    emit({"event": "end", "t": time.time()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--minutes", type=float)
    ap.add_argument("--mix", choices=MIXES, default="alternating")
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--workloads", type=Path, default=DATA / "workloads/workloads.jsonl")
    args = ap.parse_args()
    try:
        if args.probe:
            probe(args.url, args.workloads)
        else:
            load(args.url, args.minutes, args.mix)
    except HTTPError as e:
        ap.exit(1, f"HTTP {e.code}: {e.read().decode(errors='replace')}\n")
    except (OSError, URLError, ValueError, KeyError, TypeError) as e:
        ap.exit(1, f"power client: {e}\n")


if __name__ == "__main__":
    main()
