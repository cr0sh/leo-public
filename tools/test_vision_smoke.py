#!/usr/bin/env python3
"""Offline tests for the PNG and WebP fixtures and HTTP smoke client (no Leo processes)."""

import argparse
import base64
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import io
import json
from pathlib import Path
import struct
from threading import Thread
import unittest
import zlib


spec = importlib.util.spec_from_file_location("vision_smoke", Path(__file__).with_name("vision-smoke.py"))
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def read_png(data):
    """Check PNG framing and CRCs, then return the RGB scanlines for our filter-0 fixtures."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    stream = io.BytesIO(data[8:])
    chunks = {}
    while header := stream.read(8):
        length, kind = struct.unpack(">I4s", header)
        payload = stream.read(length)
        assert zlib.crc32(kind + payload) == struct.unpack(">I", stream.read(4))[0]
        chunks[kind] = payload
    assert list(chunks) == [b"IHDR", b"IDAT", b"IEND"] and not chunks[b"IEND"]
    w, h, *layout = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert layout == [8, 2, 0, 0, 0]
    raw = zlib.decompress(chunks[b"IDAT"])
    stride = 1 + 3 * w
    assert len(raw) == stride * h and all(byte == 0 for byte in raw[::stride])
    return w, h, [raw[i + 1:i + stride] for i in range(0, len(raw), stride)]


def read_solid_webp(data):
    """Check the RIFF framing of a one-color VP8L fixture, then return its size and color."""
    assert data[:4] == b"RIFF" and data[8:16] == b"WEBPVP8L"
    assert struct.unpack("<I", data[4:8])[0] == len(data) - 8
    payload = data[20:]
    assert struct.unpack("<I", data[16:20])[0] == len(payload) and len(payload) % 2 == 0 and payload[0] == 0x2F
    header = struct.unpack("<I", payload[1:5])[0]
    assert header >> 28 == 0  # No alpha hint, version 0.
    bits = [(byte >> i) & 1 for byte in payload[5:] for i in range(8)]

    def take(n):
        value = sum(bit << i for i, bit in enumerate(bits[:n]))
        del bits[:n]
        return value

    assert take(3) == 0  # No transform, color cache or meta prefix codes.
    symbols = []
    for _ in range(4):  # Green, red, blue, alpha: simple codes of one 8-bit symbol.
        assert take(3) == 0b101
        symbols.append(take(8))
    green, red, blue, alpha = symbols
    assert (take(3), take(1)) == (0b001, 0) and not any(bits)
    assert alpha == 255
    return (header & 0x3FFF) + 1, ((header >> 14) & 0x3FFF) + 1, (red, green, blue)


def sse_delta(delta, finish=None):
    frame = {"id": "chatcmpl-test", "choices": [{"delta": delta, "finish_reason": finish}]}
    return b"data: " + json.dumps(frame).encode() + b"\r\n\r\n"


@contextmanager
def fake_endpoint(replies, modalities=("text", "image")):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"object": "list", "data": [{"id": "leo", "input_modalities": modalities}]}).encode()
            self.send_response(200 if self.path == "/v1/models" else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            i = len(requests)
            requests.append((self.path, request))
            status, counts, body, *usage = replies[i]
            sse = isinstance(body, bytes)
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream" if sse else "application/json")
            if counts is not None and len(counts) == 5:
                for key, value in zip(smoke.VISION_HEADERS, counts):
                    self.send_header(key, str(value))
            elif counts is not None:
                self.send_header("X-Leo-Vision-Hits", str(counts[0]))
                self.send_header("X-Leo-Vision-Misses", str(counts[1]))
            if not sse:
                if isinstance(body, str) and status == 200:
                    answer = body
                    body = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": body}}]}
                    if usage:
                        prompt, cached = usage[0]
                        body["usage"] = {"prompt_tokens": prompt, "prompt_tokens_details": {"cached_tokens": cached}}
                        body["choices"][0]["logprobs"] = {"content": [{"token": answer, "logprob": -0.25}]}
                else:
                    body = {"error": {"type": "invalid_request_error", "message": body}}
                body = json.dumps(body).encode()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield smoke.Smoke(f"http://127.0.0.1:{server.server_port}/v1", timeout=2), requests
        finally:
            server.shutdown()
            thread.join()


class VisionSmokeTest(unittest.TestCase):
    def test_png_contents(self):
        for rgb in [(255, 0, 0), (0, 0, 255)]:
            w, h, rows = read_png(smoke.solid(rgb))
            self.assertEqual((w, h), (256, 256))
            self.assertTrue(all(row == bytes(rgb) * w for row in rows))
        for text in ("7421", "2147"):
            w, h, rows = read_png(smoke.ocr_image(text))
            self.assertEqual((w, h), (432, 176))
            got = [tuple(sum((row[3 * (32 + (6 * i + x) * 16)] == 0) << (4 - x) for x in range(5))
                         for row in rows[32:144:16]) for i in range(4)]
            self.assertEqual(got, [smoke.FONT[c] for c in text])
        with self.assertRaises(zlib.error):
            read_png(smoke.png_with_idat(256, 256, b"not a zlib stream"))

    def test_webp_contents(self):
        for rgb in [(0, 255, 0), (12, 34, 56)]:
            self.assertEqual(read_solid_webp(smoke.solid_webp(rgb)), (256, 256, rgb))
        self.assertEqual(read_solid_webp(smoke.solid_webp((1, 2, 3), 3, 5)), (3, 5, (1, 2, 3)))

    def test_full_run_requests_and_evidence(self):
        stream = sse_delta({"role": "assistant"}) + sse_delta({"content": "red"}) + b"data: [DONE]\n\n"
        replies = [
            (200, None, "4"), (200, (0, 1), "Red."), (200, (0, 1), "blue"), (200, (1, 0), "red"),
            (200, (2, 0), "Ready."), (200, (2, 0), "red"),
            (200, (2, 0), "READY"), (200, (2, 0), "blue"), (200, (1, 0), "red"),
            (200, None, stream), (200, None, "4"), (400, None, "only inline data:"),
            (400, None, "8193x16, over the limits"), (400, None, "invalid PNG image"),
            (200, (0, 1), "7421"), (200, (0, 1), "2147"), (200, (0, 1), "Green"), (200, None, "4"),
        ]
        with fake_endpoint(replies) as (client, requests):
            client.run(compare_text="4")
        self.assertEqual(len(requests), len(replies))
        self.assertTrue(all(c["passed"] for c in client.cases))
        for path, payload in requests:
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual((payload["temperature"], payload["thinking"]), (0, {"type": "disabled"}))
        cases = {case["name"]: case for case in client.cases}

        def messages(name):
            return cases[name]["request"]["messages"]

        red, blue = (messages(name)[0]["content"] for name in ("red_cold", "blue_cold"))
        self.assertEqual(red[1], blue[1])
        self.assertNotEqual(red[0], blue[0])
        digits_a, digits_b = (messages(name)[0]["content"] for name in ("ocr_cold_1", "ocr_cold_2"))
        self.assertEqual(digits_a[1], digits_b[1])
        self.assertNotEqual(digits_a[0], digits_b[0])
        # Check that the same actual assistant reply and original attachments are sent in the next turn.
        previous = [messages(color + "_first_followup") for color in ("red", "blue")]
        self.assertEqual(previous[0][0]["content"][:2], [red[0], blue[0]])
        self.assertEqual(previous[1][0]["content"][:2], [blue[0], red[0]])
        for color, history in zip(("red", "blue"), previous):
            self.assertEqual(history[0], messages(color + "_first_initial")[0])
            self.assertEqual(history[1], {"role": "assistant", "content": cases[color + "_first_initial"]["answer"]})
        self.assertEqual(previous[0][2], previous[1][2])
        duplicate = messages("duplicate_positions")[0]["content"]
        self.assertEqual(duplicate[:2], [red[0], red[0]])
        self.assertTrue(cases["cancel_stream"]["disconnected"])
        self.assertEqual(cases["cancel_stream"]["first_content"], "red")
        self.assertEqual(len(cases["cancel_stream"]["sse_frames"]), 2)
        encoded = messages("refuse_oversized_image")[0]["content"][0]["image_url"]["url"].split(",", 1)[1]
        self.assertEqual(read_png(base64.b64decode(encoded))[:2], (8193, 16))
        prefix, encoded = messages("green_webp_cold")[0]["content"][0]["image_url"]["url"].split(",", 1)
        self.assertEqual(prefix, "data:image/webp;base64")
        self.assertEqual(read_solid_webp(base64.b64decode(encoded)), (256, 256, (0, 255, 0)))

    def test_expected_vision_off_refusal(self):
        with fake_endpoint([(200, None, "4"), (400, None, "vision disabled"), (200, None, "4")]) as (client, _):
            client.run(vision_off=True)

    def test_input_modalities_are_read_from_models(self):
        with fake_endpoint([], ["text"]) as (client, _):
            self.assertEqual(client.input_modalities(), ["text"])
        with fake_endpoint([]) as (client, _):
            self.assertEqual(client.input_modalities(), ["text", "image"])

    def run_http(self, modalities, replies, vision_off):
        args = argparse.Namespace(base_url=None, timeout=2, model=None, compare_vision_off=None, kv=False,
                                  kv_evicted=False, vision_off=vision_off)
        report = {}
        with fake_endpoint(replies, modalities) as (client, _):
            args.base_url = f"http://{client.host}:{client.port}"
            smoke.run_http(args, report)
        return report

    def test_run_http_checks_the_advertised_modalities(self):
        off = [(200, None, "4"), (400, None, "vision disabled"), (200, None, "4")]
        report = self.run_http(["text"], off, vision_off=True)
        self.assertEqual(report["input_modalities"], ["text"])
        # A mismatch fails before any chat request.
        for modalities, vision_off in [(["text"], False), (["text", "image"], True)]:
            with self.subTest(modalities=modalities, vision_off=vision_off):
                with self.assertRaisesRegex(smoke.SmokeError, "input_modalities"):
                    self.run_http(modalities, [], vision_off)

    def test_wrong_answers_and_counts_fail(self):
        for counts, answer, error in [((0, 1), "red or blue", "expected exactly"),
                                      ((1, 0), "red", "expected headers"),
                                      (None, "red", "expected headers")]:
            with self.subTest(counts=counts, answer=answer):
                with fake_endpoint([(200, counts, answer)]) as (client, _):
                    with self.assertRaisesRegex(smoke.SmokeError, error):
                        client.probe("image", [smoke.user("test")], answer="red", counts=(0, 1))

    def kv_replies(self, warm):
        """A passing --kv run at the measured layout: 13 tokens per padding line, 185 rows, a 2-token head, and
        410 tokens of trailer, question and footer."""
        cold = (1, 0, 1, 0, 1)
        return [
            (200, None, "4", (2000, 0)), (200, None, "4", (2000, 1920)),
            (200, None, "x", (412, 0)), (200, None, "x", (1712, 0)),
            # red: span [1302, 1487], prompt 1897, furthest hit 1792 (past 1487 + 131).
            (200, cold, "red", (1897, 1280)), (200, warm, "Red", (1897, 1792)), (200, warm, "Red", (1897, 1792)),
            (200, warm, "red", (1920, 1792)),
            # blue: same place; the hit stops at the last checkpoint before 1302.
            (200, cold, "blue", (1897, 1280)),
            # late: 331 lines, span [4305, 4490], prompt 4900, hit 4864.
            (200, cold, "green", (4900, 4096)), (200, warm, "green", (4900, 4864)),
            # crossing: 308 lines, span [4006, 4191], prompt 4601, hit 4480.
            (200, cold, "yellow", (4601, 3968)), (200, warm, "yellow", (4601, 4480)),
        ]

    def test_kv_run_requests_and_evidence(self):
        replies = self.kv_replies((1, 1, 0, 0, 0))
        with fake_endpoint(replies) as (client, requests):
            client.run_kv()
        self.assertEqual(len(requests), len(replies))
        self.assertEqual(client.failures, [])
        cases = {case["name"]: case for case in client.cases}
        self.assertTrue(all(c["passed"] for c in client.cases))
        self.assertEqual(cases["red_cold"]["estimated_span"], [1302, 1487])
        self.assertEqual(cases["red_cold"]["expected_hit"], 1792)
        self.assertEqual(cases["late_cold"]["estimated_span"], [4305, 4490])
        self.assertEqual(cases["crossing_cold"]["estimated_span"], [4006, 4191])
        self.assertTrue(all(cases[f"{n}_cold"]["rows_covered_by_hit"] for n in ("red", "late", "crossing")))
        self.assertEqual(cases["red_warm"]["vs_cold"]["first_token_difference"], 0)
        self.assertTrue(cases["red_warm_again"]["vs_warm"]["bit_identical"])
        self.assertTrue(all(p["logprobs"] for _, p in requests[4:7]))
        # Every image is followed by the trailer before the question.
        content = requests[4][1]["messages"][0]["content"]
        self.assertEqual([p["type"] for p in content], ["text", "image_url", "text", "text"])
        self.assertTrue(content[2]["text"].startswith("Aside 0:"))

    def test_kv_evicted_expects_zero_encodes(self):
        with fake_endpoint(self.kv_replies((1, 0, 0, 1, 0))) as (client, _):
            client.run_kv(evicted=True)
        self.assertEqual(client.failures, [])

    def test_kv_collects_every_failure(self):
        replies = self.kv_replies((1, 1, 0, 0, 0))
        replies[8] = (200, (1, 0, 1, 0, 1), "blue", (1897, 1792))  # blue hit past its start
        replies[10] = (200, (1, 0, 1, 0, 1), "green", (4900, 4864))  # the warm late image encoded again
        with fake_endpoint(replies) as (client, requests):
            with self.assertRaisesRegex(smoke.SmokeError, "2 checks failed"):
                client.run_kv()
        self.assertEqual(len(requests), len(replies))
        self.assertEqual([f["case"] for f in client.failures], ["blue_same_size", "late_warm"])
        self.assertIn("last checkpoint before its start", client.failures[0]["error"])
        self.assertIn("expected headers", client.failures[1]["error"])

    def test_prefix_logs_agree(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d, "a.jsonl"), Path(d, "b.jsonl")
            row = {"id": 1, "ctx": 100, "planned": 64, "agreed": 64, "rank": 0}
            a.write_text(json.dumps(row) + "\n")
            b.write_text(json.dumps(dict(row, rank=1)) + "\n")
            self.assertEqual(smoke.prefix_agreement(a, b)["agreed_tokens"], 64)
            b.write_text(json.dumps(dict(row, agreed=32)) + "\n")
            with self.assertRaisesRegex(smoke.SmokeError, "differ"):
                smoke.prefix_agreement(a, b)

    def test_role_or_terminal_frame_does_not_prove_admission(self):
        for suffix in [b"", b"data: [DONE]\n\n", sse_delta({"content": "red"}, "stop")]:
            with self.assertRaises(smoke.SmokeError):
                smoke.first_content(io.BytesIO(sse_delta({"role": "assistant"}) + suffix), [])


if __name__ == "__main__":
    unittest.main()
