#!/usr/bin/env python3
"""Functional (not timed) acceptance of an already-running Leo vision endpoint."""

import argparse
import base64
from contextlib import contextmanager
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
import math
from pathlib import Path
import re
import signal
import struct
import sys
from urllib.parse import urlsplit
import zlib


COLOR_PROMPT = "What color fills the image? Answer with just the color word."
OCR_PROMPT = "Transcribe the text in the image exactly. Output only the text."
OCR_TEXTS = ("7421", "2147")
FOLLOWUP = "What color was the first image in my previous message? Answer with just the color word."
TEXT_PROMPT = "What is 2 + 2? Answer with only the digit."
CACHE_HEADERS = ("x-leo-vision-hits", "x-leo-vision-misses")
# Every per-request image counter the server reports (recorded on every case; checked where a case says).
VISION_HEADERS = ("x-leo-vision-images", "x-leo-vision-hits", "x-leo-vision-misses", "x-leo-vision-kv-only",
                  "x-leo-vision-retries")
MAX_RESPONSE = 1 << 20
# KV-reuse mode: numbered padding lines put an image late in a long prompt. The prefill chunk is 4096 tokens.
CHUNK = 4096
# Prompt tokens before the first message's text (measured), and the rows a hit needs before an image it covers
# without rows (the model's window plus the Engram lookback).
HEAD_TOKENS = 2
ROW_LOOKBACK = 131
# Lines of padding between an image and its question (about 13 tokens each): the furthest hit, a multiple of 128
# within the prompt but its last token, then lies past the image's end plus ROW_LOOKBACK.
TRAILER_LINES = 30
FOLLOWUP_KV = "What color was the image in my previous message? Answer with just the color word."


def trailer():
    return "".join(f"Aside {i}: more padding between the image and the question.\n" for i in range(TRAILER_LINES))


def filler(lines):
    return "".join(f"Note {i}: this line is padding and carries no information.\n" for i in range(lines))

# Five-column, seven-row bitmap glyphs. No font files or imaging libraries needed.
FONT = {
    "7": (31, 1, 2, 4, 8, 8, 8),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "2": (14, 17, 1, 2, 4, 8, 31),
    "1": (4, 12, 4, 4, 4, 4, 14),
}


def png_with_idat(width, height, idat):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )


def png(width, height, rows):
    return png_with_idat(width, height, zlib.compress(b"".join(b"\x00" + row for row in rows)))


def solid(rgb, width=256, height=256):
    return png(width, height, [bytes(rgb) * width] * height)


def ocr_image(text):
    scale, margin = 16, 2  # Logical pixels; scale each to a 16x16 block.
    white, black = b"\xff" * (3 * scale), b"\x00" * (3 * scale)
    width = (len(text) * 6 - 1 + 2 * margin) * scale
    blank = b"\xff" * (3 * width)
    rows = [blank] * (margin * scale)
    for y in range(7):
        glyphs = [b"".join(black if FONT[c][y] & (1 << x) else white for x in range(4, -1, -1))
                  for c in text]
        rows.extend([white * margin + white.join(glyphs) + white * margin] * scale)
    rows.extend([blank] * (margin * scale))
    return png(width, len(rows), rows)


def solid_webp(rgb, width=256, height=256):
    """A lossless (VP8L) WebP of one opaque color: every prefix code has a single symbol, so pixels take 0 bits."""
    bits = [0, 0, 0]  # No transform, no color cache, no meta prefix codes.

    def put(value, n):
        bits.extend((value >> i) & 1 for i in range(n))

    # Simple codes, in order green, red, blue, alpha, distance: one 8-bit symbol each (distance: one 1-bit 0).
    for symbol in (rgb[1], rgb[0], rgb[2], 255):
        put(0b101, 3)
        put(symbol, 8)
    put(0b001, 3)
    put(0, 1)
    bits.extend([0] * (-len(bits) % 8))
    stream = bytes(sum(bit << i for i, bit in enumerate(bits[j:j + 8])) for j in range(0, len(bits), 8))
    payload = b"\x2f" + struct.pack("<I", (width - 1) | (height - 1) << 14) + stream
    payload += b"\x00" * (len(payload) % 2)
    return b"RIFF" + struct.pack("<I", 12 + len(payload)) + b"WEBPVP8L" + struct.pack("<I", len(payload)) + payload


def data_url(data, media_type="image/png"):
    return f"data:{media_type};base64," + base64.b64encode(data).decode("ascii")


def user(text, *images):
    if images:
        text = [{"type": "image_url", "image_url": {"url": url}} for url in images] + [
            {"type": "text", "text": text}
        ]
    return {"role": "user", "content": text}


class SmokeError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise SmokeError(message)


def matches(answer, expected):
    # Permit surrounding whitespace, case and one final period, not hedging or another answer.
    return re.sub(r"\s+", " ", answer.strip()).removesuffix(".").casefold() == expected.casefold()


@contextmanager
def deadline(seconds):
    # The socket timeout alone is per operation and will not bound a slow-drip SSE stream.
    def expired(_signum, _frame):
        raise SmokeError(f"HTTP request exceeded the {seconds:g}s deadline")

    old_handler = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def first_content(response, frames):
    """SSE: save evidence up to a live content delta, not the initial role or final frame."""
    pending = []
    remaining = MAX_RESPONSE
    while remaining:
        line = response.readline(remaining + 1)
        remaining -= len(line)
        require(remaining >= 0, "SSE response exceeded read limit")
        require(line, "SSE ended before a live content delta")
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            pending.append(line[5:].removeprefix(b" "))
        elif not line and pending:
            event = b"\n".join(pending)
            pending.clear()
            require(event != b"[DONE]", "SSE finished before a live content delta")
            frame = json.loads(event)
            frames.append(frame)
            require("error" not in frame, "SSE returned an error before content")
            for choice in frame.get("choices", []):
                require(choice["finish_reason"] is None, "SSE sent a terminal chunk before live content")
                delta = choice["delta"]
                require("reasoning_content" not in delta, "SSE unexpectedly returned reasoning")
                content = delta.get("content")
                if isinstance(content, str) and content:
                    require(bool(frame.get("id")), "SSE content chunk omitted the request ID")
                    return content
    raise SmokeError("SSE response exceeded read limit")


class Smoke:
    def __init__(self, base_url, timeout=30, model=None):
        url = urlsplit(base_url)
        require(url.scheme in ("http", "https") and url.hostname and not (
            url.username is not None or url.query or url.fragment
        ), "expected an HTTP(S) base URL without credentials, query or fragment")
        path = url.path.rstrip("/")
        base = path + ("" if path.endswith("/v1") else "/v1")
        self.path = base + "/chat/completions"
        self.models_path = base + "/models"
        self.connection = HTTPSConnection if url.scheme == "https" else HTTPConnection
        self.host, self.port = url.hostname, url.port
        self.timeout = timeout
        self.model = model
        self.cases = []
        # --kv: the checks that failed, each with its case (every case still runs).
        self.failures = []

    def input_modalities(self):
        """`input_modalities` the server advertises on GET /v1/models for the model under test (the explicit
        --model, else the first listed)."""
        conn = self.connection(self.host, self.port, timeout=self.timeout)
        try:
            with deadline(self.timeout):
                conn.request("GET", self.models_path, headers={"Accept": "application/json", "Connection": "close"})
                with conn.getresponse() as response:
                    require(response.status == 200, f"GET {self.models_path} returned HTTP {response.status}")
                    raw = response.read(MAX_RESPONSE + 1)
                    require(len(raw) <= MAX_RESPONSE, "models response exceeded read limit")
        finally:
            conn.close()
        models = json.loads(raw)["data"]
        if self.model is not None:
            models = [m for m in models if m.get("id") == self.model]
        require(bool(models), "the server lists no matching model")
        return models[0]["input_modalities"]

    def probe(self, name, messages, *, answer=None, counts=None, status=200, refusal=None, disconnect=False,
              vision=None, logprobs=False, max_tokens=None, finish=("stop",)):
        """`counts`: the expected (hits, misses) headers, None for absent. `vision`: further expected counters,
        e.g. {"x-leo-vision-retries": 1}. `finish`: the finish reasons accepted."""
        payload = {
            "messages": messages,
            "temperature": 0,
            "thinking": {"type": "disabled"},
            "max_tokens": max_tokens or (256 if disconnect else 24),
            "stream": disconnect,
        }
        if logprobs:
            payload["logprobs"] = True
        if self.model is not None:
            payload["model"] = self.model
        case = {
            "name": name,
            "request": payload,
            "expected": {
                "http_status": status,
                "answer": answer,
                "vision_counts": dict(zip(CACHE_HEADERS, counts)) if counts is not None else None,
                "vision": vision,
                "refusal_message_contains": refusal,
                "disconnect_after_content": disconnect,
            },
        }
        self.cases.append(case)
        conn = self.connection(self.host, self.port, timeout=self.timeout)
        try:
            with deadline(self.timeout):
                conn.request("POST", self.path, json.dumps(payload), {
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream" if disconnect else "application/json",
                    "Connection": "close",
                })
                with conn.getresponse() as response:
                    headers = {key: response.headers.get_all(key) for key in CACHE_HEADERS}
                    counters = {key: response.headers.get(key) for key in VISION_HEADERS}
                    case.update(http_status=response.status, headers=headers, vision=counters,
                                content_type=response.headers.get("Content-Type"))
                    if disconnect and response.status == 200:
                        require(response.headers.get_content_type() == "text/event-stream", "expected SSE")
                        case["sse_frames"] = []
                        case["first_content"] = first_content(response, case["sse_frames"])
                    else:
                        raw = response.read(MAX_RESPONSE + 1)
                        require(len(raw) <= MAX_RESPONSE, "JSON response exceeded read limit")
                        case["response"] = raw.decode("utf-8", errors="replace")
                        body = json.loads(raw)
                        case["response"] = body
                        usage = body.get("usage") or {} if isinstance(body, dict) else {}
                        case["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                        case["prompt_tokens"] = usage.get("prompt_tokens")
        finally:
            conn.close()
        require(case["http_status"] == status, f"expected HTTP {status}, got {case['http_status']}")
        expected_headers = {key: None if counts is None else [str(counts[i])]
                            for i, key in enumerate(CACHE_HEADERS)}
        require(headers == expected_headers, f"expected headers {expected_headers}, got {headers}")
        for key, value in (vision or {}).items():
            require(counters[key] == str(value), f"expected {key}: {value}, got {counters[key]}")
        content = None
        if disconnect:
            case["disconnected"] = True
        elif status == 400:
            error = body["error"]
            msg = error["message"]
            require(error["type"] == "invalid_request_error" and isinstance(msg, str) and bool(msg),
                    "expected an OpenAI invalid_request_error")
            if refusal is not None:
                require(refusal in msg, f"expected refusal mentioning {refusal!r}, got {msg!r}")
        else:
            require(len(body["choices"]) == 1, "expected one chat choice")
            choice = body["choices"][0]
            require(choice["finish_reason"] in finish, "response did not stop normally")
            msg = choice["message"]
            require(msg["role"] == "assistant" and "reasoning_content" not in msg and "tool_calls" not in msg,
                    "expected plain assistant content")
            content = msg["content"]
            require(isinstance(content, str) and bool(content.strip()), "assistant content was empty")
            case["answer"] = content
            if logprobs:
                case["logprobs"] = [(t["token"], t["logprob"]) for t in (choice.get("logprobs") or {}).get("content") or []]
            if answer is not None:
                require(matches(content, answer), f"expected exactly {answer!r}, got {content!r}")
        case["passed"] = True
        return content

    def run(self, vision_off=False, compare_text=None):
        red, blue = (data_url(solid(rgb)) for rgb in ((255, 0, 0), (0, 0, 255)))
        text = self.probe("text_before", [user(TEXT_PROMPT)], answer="4")
        if compare_text is not None:
            require(text == compare_text, "text answer differs from the vision-off baseline")
        if vision_off:
            self.probe("image_while_disabled", [user(COLOR_PROMPT, red)], status=400)
        else:
            self.probe("red_cold", [user(COLOR_PROMPT, red)], answer="red", counts=(0, 1))
            self.probe("blue_cold", [user(COLOR_PROMPT, blue)], answer="blue", counts=(0, 1))
            self.probe("red_warm", [user(COLOR_PROMPT, red)], answer="red", counts=(1, 0))
            for first, second, expected in [(red, blue, "red"), (blue, red, "blue")]:
                # Use a real assistant turn but don't put either answer in its content or the follow-up prompt.
                initial = user("Look at these two images. Reply only READY without describing them.", first, second)
                ready = self.probe(f"{expected}_first_initial", [initial], answer="READY", counts=(2, 0))
                history = [initial, {"role": "assistant", "content": ready}]
                self.probe(f"{expected}_first_followup", history + [user(FOLLOWUP)], answer=expected, counts=(2, 0))
            self.probe("duplicate_positions", [user("Both images are the same. What color are they? "
                                                   "Answer with just the color word.", red, red)],
                       answer="red", counts=(1, 0))
            self.probe("cancel_stream", [user("Name the color shown and repeat that word 200 times, "
                                               "separated by spaces, without stopping early.", red)],
                       disconnect=True)  # SSE sends its headers before the counters are known: none
            after_cancel = self.probe("text_after_cancel", [user(TEXT_PROMPT)], answer="4")
            require(after_cancel == text, "text answer changed after stream disconnect")
            self.probe("refuse_remote_url", [user(COLOR_PROMPT, "https://example.invalid/no-image.png")],
                       status=400, refusal="only inline data:")
            self.probe("refuse_oversized_image", [user(COLOR_PROMPT, data_url(solid((255, 0, 0), 8193, 16)))],
                       status=400, refusal="8193x16, over the limits")
            # Valid PNG header and chunk CRCs; pixel decoding must refuse the broken zlib data.
            corrupt = data_url(png_with_idat(256, 256, b"not a zlib stream"))
            self.probe("refuse_corrupt_pixels", [user(COLOR_PROMPT, corrupt)], status=400,
                       refusal="invalid PNG image")
            for index, expected in enumerate(OCR_TEXTS, start=1):
                self.probe(f"ocr_cold_{index}", [user(OCR_PROMPT, data_url(ocr_image(expected)))],
                           answer=expected, counts=(0, 1))
            self.probe("green_webp_cold", [user(COLOR_PROMPT, data_url(solid_webp((0, 255, 0)), "image/webp"))],
                       answer="green", counts=(0, 1))
        after = self.probe("text_after_refusals", [user(TEXT_PROMPT)], answer="4")
        require(after == text, "text answer changed after refusal")

    def calibrate(self, name, lines):
        """Prompt tokens of the text-only color question after `lines` padding lines and the trailer (any answer)."""
        self.probe(name, [parts(filler(lines), trailer(), COLOR_PROMPT)], finish=("stop", "length"))
        return self.cases[-1]["prompt_tokens"]

    def soft(self, name, check):
        """Runs `check` (a probe, or a callable expectation); a failure is recorded in `failures`, not raised, so
        every case runs."""
        try:
            return check()
        except (SmokeError, OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
            self.failures.append({"case": name, "error": f"{type(exc).__name__}: {exc}"})
            return None

    def expect(self, name, condition, message):
        self.soft(name, lambda: require(condition(), message))

    def run_kv(self, evicted=False):
        """KV prefix reuse with images, on a fresh launch with an isolated prefix cache (see docs/vision-serving.md).
        `evicted`: the launch keeps no projected rows (`--vision-cache-mib 0`), so a warm image whose spans the hit
        covers (with the row lookback) needs zero encodes. Every case runs; failures are collected, then raised.

        Each image prompt is padding, the image, the trailer (~30 numbered lines) and the question: a hit ends on a
        multiple of 128 within the prefilled context (the prompt but its last token), so the trailer puts the furthest
        hit past the image's end plus the row lookback."""
        red, blue, green, yellow = (data_url(solid(rgb)) for rgb in (
            (255, 0, 0), (0, 0, 255), (0, 160, 0), (255, 230, 0)))
        cold = {"x-leo-vision-kv-only": 0, "x-leo-vision-retries": 1}

        long_text = [parts(filler(150), TEXT_PROMPT)]
        self.soft("text_long_cold", lambda: self.probe("text_long_cold", long_text, answer="4"))
        self.soft("text_long_warm", lambda: self.probe("text_long_warm", long_text, answer="4"))
        self.expect("text_long_warm", lambda: self.cases[-1]["cached_tokens"] > 0,
                    "a repeated text prompt did not hit the prefix cache")

        # Positions: padding tokens per line and the image's rows, from prompt token counts (estimates, recorded).
        p0, p1 = self.calibrate("calibrate_0", 0), self.calibrate("calibrate_100", 100)
        require(isinstance(p0, int) and isinstance(p1, int), "calibration reported no prompt tokens")
        per_line = (p1 - p0) / 100
        rows = None

        def start(lines):  # estimated first image position: the template's head is two tokens
            return round(HEAD_TOKENS + per_line * lines)

        def request(lines, url):
            return [parts(filler(lines), url, trailer(), COLOR_PROMPT)]

        def image(name, lines, url, color):
            """Cold, then warm (twice for the first image); expectations from the cold prompt's token count."""
            nonlocal rows
            messages = request(lines, url)
            self.soft(f"{name}_cold", lambda: self.probe(f"{name}_cold", messages, answer=color, counts=(0, 1),
                                                         vision=cold, logprobs=True))
            cold_case = self.cases[-1]
            prompt = cold_case.get("prompt_tokens")
            if not isinstance(prompt, int):
                self.failures.append({"case": f"{name}_cold", "error": "no prompt_tokens"})
                return None
            if rows is None:
                rows = prompt - p1  # the first image sits after 100 lines
            span = [start(lines), start(lines) + rows]
            hit = (prompt - 1) // 128 * 128
            covered = hit >= span[1] + ROW_LOOKBACK
            cold_case.update(estimated_span=span, expected_hit=hit, rows_covered_by_hit=covered)
            self.expect(f"{name}_cold", lambda: abs(prompt - (span[1] + p0 - HEAD_TOKENS)) <= 3,
                        f"the layout estimate {span} does not add up to {prompt} prompt tokens")
            if evicted and covered:
                counts, vision = (0, 0), {"x-leo-vision-kv-only": 1, "x-leo-vision-retries": 0}
            elif evicted:
                counts, vision = (0, 1), cold
            else:
                counts, vision = (1, 0), {"x-leo-vision-kv-only": 0, "x-leo-vision-retries": 0}
            warm = []
            for suffix in ("warm", "warm_again") if name == "red" else ("warm",):
                case = f"{name}_{suffix}"
                self.soft(case, lambda: self.probe(case, messages, answer=color, counts=counts, vision=vision,
                                                   logprobs=True))
                warm.append(self.cases[-1])
                self.expect(case, lambda: self.cases[-1]["cached_tokens"] == hit,
                            f"expected a hit of {hit} (prompt {prompt}), got {self.cases[-1].get('cached_tokens')}")
            warm[0]["vs_cold"] = logprob_diff(cold_case, warm[0])
            if len(warm) > 1:
                warm[1]["vs_warm"] = logprob_diff(warm[0], warm[1])
            return {"messages": messages, "answer": warm[0].get("answer") or color, "hit": hit, "counts": counts,
                    "vision": vision, "span": span}

        first = image("red", 100, red, "red")
        if first is not None:
            history = first["messages"] + [{"role": "assistant", "content": first["answer"]}, user(FOLLOWUP_KV)]
            self.soft("red_followup", lambda: self.probe("red_followup", history, answer="red",
                                                         counts=first["counts"], vision=first["vision"]))
            self.expect("red_followup", lambda: self.cases[-1]["cached_tokens"] >= first["hit"],
                        "the follow-up lost the image prefix")

            # Same size, same place, other pixels: the text before the image hits, up to the last checkpoint before
            # its start, and nothing past it.
            self.soft("blue_same_size", lambda: self.probe("blue_same_size", request(100, blue), answer="blue",
                                                           counts=(0, 1), vision=cold))
            before = (first["span"][0] + 2) // 128 * 128
            self.expect("blue_same_size", lambda: self.cases[-1]["cached_tokens"] <= before,
                        f"a different image hit past the last checkpoint before its start ({before})")

        if rows is None:
            raise SmokeError(f"{len(self.failures)} checks failed; the image rows are unknown: {self.failures}")
        late_lines = math.ceil((CHUNK + 200 - HEAD_TOKENS) / per_line)
        crossing_lines = round((CHUNK - rows // 2 - HEAD_TOKENS) / per_line)
        late = image("late", late_lines, green, "green")
        if late is not None:
            self.expect("late_cold", lambda: late["span"][0] > CHUNK,
                        f"the late image is estimated at {late['span']}, not past {CHUNK}")
        crossing = image("crossing", crossing_lines, yellow, "yellow")
        if crossing is not None:
            self.expect("crossing_cold", lambda: crossing["span"][0] < CHUNK < crossing["span"][1],
                        f"the image is estimated at {crossing['span']}, not across {CHUNK}")
        if self.failures:
            raise SmokeError(f"{len(self.failures)} checks failed, the first: {self.failures[0]}")


def parts(*items):
    """A user message of text and `data:` image parts in the given order (empty text skipped)."""
    content = [{"type": "image_url", "image_url": {"url": item}} if item.startswith("data:")
               else {"type": "text", "text": item} for item in items if item]
    return {"role": "user", "content": content}


def logprob_diff(a, b):
    """Answers and sampled-token logprobs of two cases: equal answers, the first differing token, and the largest
    logprob difference over the tokens both share before it."""
    ta, tb = a.get("logprobs") or [], b.get("logprobs") or []
    same = 0
    while same < min(len(ta), len(tb)) and ta[same][0] == tb[same][0]:
        same += 1
    deltas = [abs(ta[i][1] - tb[i][1]) for i in range(same)]
    return {"same_answer": a.get("answer") == b.get("answer"), "tokens": [len(ta), len(tb)],
            "first_token_difference": None if same == len(ta) == len(tb) else same,
            "max_abs_logprob_difference": max(deltas, default=0.0),
            "bit_identical": ta == tb}


def prefix_agreement(rank0, rank1):
    """Both ranks' prefix.jsonl of one launch: every request on both, with the same plan, context and agreed
    tokens."""
    def load(path):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return {r["id"]: r for r in rows}

    a, b = load(rank0), load(rank1)
    keys = ("ctx", "planned", "agreed")
    mismatches = [{"id": i, "rank0": {k: a[i].get(k) for k in keys}, "rank1": {k: b[i].get(k) for k in keys}}
                  for i in sorted(a.keys() & b.keys()) if any(a[i].get(k) != b[i].get(k) for k in keys)]
    report = {"requests": len(a.keys() & b.keys()), "only_rank0": sorted(a.keys() - b.keys()),
              "only_rank1": sorted(b.keys() - a.keys()), "mismatches": mismatches,
              "agreed_tokens": sum(a[i]["agreed"] for i in a.keys() & b.keys())}
    require(not report["only_rank0"] and not report["only_rank1"], "the ranks logged different requests")
    require(not mismatches, f"{len(mismatches)} requests differ between the ranks")
    return report


def run_http(args, report):
    smoke = Smoke(args.base_url, args.timeout, args.model)
    report["cases"] = smoke.cases
    report["failures"] = smoke.failures
    # The advertisement must match how the launch was started: images by default, text only with --no-vision.
    expected = ["text"] if args.vision_off else ["text", "image"]
    report["expected_input_modalities"] = expected
    report["input_modalities"] = smoke.input_modalities()
    require(report["input_modalities"] == expected,
            f"/v1/models input_modalities {report['input_modalities']}, expected {expected}")
    compare_text = None
    if args.compare_vision_off:
        baseline = json.loads(args.compare_vision_off.read_text(encoding="utf-8"))
        require(baseline["passed"] is True and baseline["vision_off"] is True,
                "--compare-vision-off requires a passing --vision-off report")
        compare_text = next(c["answer"] for c in baseline["cases"] if c["name"] == "text_before")
        require(isinstance(compare_text, str), "vision-off report lacks a text answer")
        report["expected_vision_off_text"] = compare_text
    if args.kv or args.kv_evicted:
        smoke.run_kv(evicted=args.kv_evicted)
    else:
        smoke.run(args.vision_off, compare_text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="Leo HTTP origin, optionally ending in /v1 (required but with --prefix-logs)")
    parser.add_argument("--out", type=Path, required=True, help="directory in which to create vision-smoke.json")
    parser.add_argument("--model", help="explicit API model ID (default: the server's sole model)")
    parser.add_argument("--timeout", type=float, default=30, help="absolute per-request deadline in seconds (default 30)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--vision-off", action="store_true", help="record text and check image refusal on a text-only launch (--no-vision)")
    modes.add_argument("--compare-vision-off", type=Path, help="compare text to a passing --vision-off JSON report")
    modes.add_argument("--kv", action="store_true",
                       help="KV prefix reuse with images (a fresh launch with an isolated prefix cache)")
    modes.add_argument("--kv-evicted", action="store_true",
                       help="--kv on a launch with --vision-cache-mib 0: warm images need zero encodes")
    modes.add_argument("--prefix-logs", type=Path, nargs=2, metavar=("RANK0", "RANK1"),
                       help="check that both ranks' prefix.jsonl of one launch agree (no HTTP)")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if args.base_url is None and args.prefix_logs is None:
        parser.error("--base-url is required")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "vision-smoke.json"
    try:
        out = path.open("x", encoding="utf-8")
    except OSError as exc:
        parser.exit(1, f"{exc}\n")
    report = {"started_utc": datetime.now(timezone.utc).isoformat(), "passed": False,
              "vision_off": args.vision_off, "mode": ("kv" if args.kv else "kv-evicted" if args.kv_evicted else
                                                      "prefix-logs" if args.prefix_logs else "functional"),
              "cases": []}
    with out:
        try:
            if args.prefix_logs:
                report["prefix_agreement"] = prefix_agreement(*args.prefix_logs)
            else:
                run_http(args, report)
            report["passed"] = True
        except (SmokeError, OSError, HTTPException, ValueError, KeyError, TypeError, StopIteration, KeyboardInterrupt) as exc:
            last = report["cases"][-1]["name"] if report["cases"] else None
            report["error"] = f"{type(exc).__name__}: {exc}"
            report["last_case"] = last
            if last is not None:
                print(f"Failure after starting {last}: {report['error']}", file=sys.stderr)
            else:
                print(report["error"], file=sys.stderr)
        finally:
            report["finished_utc"] = datetime.now(timezone.utc).isoformat()
            json.dump(report, out, indent=2)
            out.write("\n")
    print(f"{'PASS' if report['passed'] else 'FAIL'}: {len(report['cases'])} HTTP cases; {path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
