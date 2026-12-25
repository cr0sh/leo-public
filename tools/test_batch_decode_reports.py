#!/usr/bin/env python3
"""Tests of the eight-stream decode profile's client and reports on synthetic runs with known answers. No GPU, ranks or
real traces. Run: python3 -m unittest discover -s tools -p 'test_*.py'"""
import argparse
import contextlib
import importlib.util
import io
import itertools
import json
import random
import tempfile
import threading
import time
import unittest
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


def tool(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


batch, cycle = tool("batch-decode-profile"), tool("batch-cycle-report")
TAGS = ("direct", "probe", "control", "logical", "inference", "estimate")


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))


class Served:
    """A served launch of eight streams that join two calls apart. A call takes 30 + 2 N + 0.5 D ms (D: its draft rows) and
    1 ms passes between two calls. The first stream to reach the cap ends; the others are cancelled one call later."""

    def __init__(self, root, name="A", seed=1, cap=60, plain=False, change=None, stalls=()):
        self.run, self.client = root / name, root / f"{name}.jsonl"
        self.rng, self.cap, self.change, self.stalls = random.Random(seed), cap, change, stalls
        self.head = dict(event="client", workload_sha256=batch.SHA256, cap=cap)
        self.calls, self.stamps, self.now = [], defaultdict(list), 1000.0
        self.streams = [dict(id=i + 1, depth=0, trace=[], tokens=0, ended=False) for i in range(batch.STREAMS)]
        (self.plain if plain else self.dspark)()
        self.is_plain = plain

    def dspark(self):
        for t in itertools.count():
            live = [s for i, s in enumerate(self.streams) if 2 * i <= t and not s["ended"]]
            # Kept drafts by the keep rule, before the cap; the block of depth 1 has one.
            ks = [s["depth"] if s["depth"] < 2 else self.rng.choice((1, 1, 2, 3, 5, 5)) for s in live]
            kept = list(ks)
            while sum(kept) + len(kept) > batch.ROW_CAP:
                kept[max(range(len(kept)), key=lambda i: (kept[i], i))] -= 1
            accepted = [self.rng.randint(0, k) for k in kept]
            if self.change == t:
                accepted[0] = (accepted[0] + 1) % (kept[0] + 1)
            n, after = sum(kept) + len(kept), [self.rng.choice((1, 5, 5, 5)) for _ in live]
            drafts, total = sum(after), sum(accepted) + len(accepted)
            ms = (30 + 2 * n + 0.5 * drafts) * (4 if t in self.stalls else 1)
            self.now += 1 + ms
            for i, (s, k, m) in enumerate(zip(live, kept, accepted)):
                s["trace"].append([s["depth"], k + 1, m, ms - 0.01 * i, n, len(live), total - m - 1, drafts])
                s["tokens"] += m + 1
                self.stamps[s["id"]] += [self.now + 0.01 * i + 0.001 * j for j in range(m + 1)]
            self.calls.append(dict(ms=ms, end=self.now, live=[s["id"] for s in live], uncapped=ks, kept=kept, accepted=accepted, n=n,
                                   drafts=drafts, tokens=total, cycles=[len(s["trace"]) - 1 for s in live]))
            for s, d in zip(live, after):
                s["depth"] = d
            if any(s["ended"] for s in self.streams):
                break
            for s in live:
                s["ended"] = s["tokens"] >= self.cap

    def plain(self):
        for t in range(self.cap):
            self.now += 25
            for i, s in enumerate(self.streams):
                if t >= 2 * i:
                    s["tokens"] += 1
                    self.stamps[s["id"]].append(self.now + 0.01 * i)
        self.streams[0]["ended"] = True

    def save(self, traced=False, routes=False, edit=None):
        """Writes both ranks' logs and the client's file; `edit(rank, records)` may damage the records first."""
        for rank in (0, 1):
            recs = [dict(event="dspark_request", rank=rank, id=s["id"], tokens=s["tokens"], conf=[], trace=[[*x[:3], x[3] + rank, *x[4:]] for x in s["trace"]])
                    for s in self.streams]
            if edit:
                edit(rank, recs)
            mode = "plain" if self.is_plain else "dspark"
            lines = ["INFO serve: admission max_sequences=8 priority_slots=1"]
            lines += [] if self.is_plain else [json.dumps(r, separators=(",", ":")) for r in recs]
            lines += [f'INFO engine: sequence ended id={s["id"]} tokens={s["tokens"]} digest=ab mode="{mode}" batched_steps=0 max_b=8 '
                      f"cycles=1 batched_cycles={len(s['trace'])} max_spec_b=8" for s in self.streams]
            path = self.run / f"rank{rank}/log"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n")
            if routes:
                write(self.run / f"rank{rank}/verify-moe.jsonl", self.routes(rank))
        out = [self.head]
        for i, s in enumerate(self.streams):
            stamps = self.stamps[s["id"]]
            done = s["ended"] and s["tokens"] >= self.cap
            out.append(dict(id=f"short-{i}", set="short", kind="stream", arrival=i, seed=i, cap=self.cap, response_id=f"chatcmpl-{s['id']}",
                            finish="length" if done else "cancelled", usage=dict(prompt_tokens=100, completion_tokens=s["tokens"]) if done else None,
                            stamps_ms=stamps, sha256="x", chain=[f"{s['tokens']}-{k}" for k in range(len(stamps) // batch.CHAIN)]))
        write(self.client, out)
        if traced:
            write(self.run / "rank0/serve-timeline.jsonl", [])
        return f"{self.run}:{self.client}"

    def routes(self, rank):
        """Two layers of routes per block: expert 0 gets one route of every row, the other routes are all distinct."""
        rows, calls = [dict(batch.moe.HEADER, rank=rank)], [c for c in self.calls if len(c["live"]) > 1]
        for t, c in enumerate(calls):
            rows.append(dict(v=1, kind="call", rank=rank, call=t, mode="batch", streams=len(c["live"]), verified=len(c["live"]), blocks=1, ok=True))
            counts = {"0": c["n"], **{str(e): 1 for e in range(1, c["n"] + 1)}}
            streams = [dict(slot=i, id=s, cycle=j, width=k + 1, uncapped=u + 1,
                            outcome=dict(accepted=m, emitted=m + 1, prepared=True, adopted=i > 0, copy=False, depth=5, ms=1))
                       for i, (s, j, k, u, m) in enumerate(zip(c["live"], c["cycles"], c["kept"], c["uncapped"], c["accepted"]))]
            rows.append(dict(v=1, kind="block", rank=rank, call=t, block=0, n=c["n"], path="grouped", streams=streams, digest=str(t),
                             layers=[dict(l=n, counts=counts) for n in range(2)]))
        return rows + [dict(v=1, kind="summary", rank=rank, calls=len(calls), blocks=len(calls), clean=True)]


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class Profile(Fixture):
    def report(self, *launches, **more):
        args = argparse.Namespace(launch=list(launches), **{"json": False, "cut": None, "versus": False, **more})
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rep = batch.report(args)
        self.assertTrue(all(r["tag"] in TAGS for t in rep["tables"] for r in t["rows"]))
        json.dumps(batch.ops.plain(rep), allow_nan=False)
        return rep, out.getvalue()

    def rows(self, rep, title):
        return next(t for t in rep["tables"] if t["title"].startswith(title))["rows"]

    def steady(self, run):
        """The last stream joins in call 14; the window is every later call with eight streams."""
        return [c for c in run.calls[15:] if len(c["live"]) == 8]

    def test_window_and_mix(self):
        run = Served(self.dir, cap=150)
        rep, text = self.report(run.save())
        want = self.steady(run)
        cycles, e2e = self.rows(rep, "Cycles")[0], self.rows(rep, "End to end")[0]
        self.assertEqual((cycles["calls"], e2e["tokens"]), (len(want), sum(c["tokens"] for c in want)))
        self.assertAlmostEqual(cycles["mean"], sum(c["ms"] for c in want) / len(want))
        self.assertAlmostEqual(cycles["r1"] - cycles["p50"], 1)
        self.assertAlmostEqual(cycles["rest"], 1, places=2)
        self.assertAlmostEqual(e2e["s"], sum(c["ms"] + 1 for c in want) / 1e3, places=4)
        self.assertAlmostEqual(e2e["mean"] * e2e["rate"], 8000)
        bands = self.rows(rep, "Mix by band")
        self.assertAlmostEqual(sum(r["time"] for r in bands), 1)
        self.assertEqual({r["key"]: r["calls"] for r in bands}.get("32", 0), sum(c["n"] == 32 for c in want))
        self.assertIn("Untraced", text)

    def test_traced_with_routes(self):
        run = Served(self.dir, seed=3)
        rep, text = self.report(run.save(traced=True, routes=True))
        want = self.steady(run)
        cut = self.rows(rep, "The row cap")[0]
        self.assertAlmostEqual(cut["before"], sum(sum(c["uncapped"]) for c in want) / len(want))
        self.assertAlmostEqual(cut["after"], sum(sum(c["kept"]) for c in want) / len(want))
        cut_calls = [any(u > k for u, k in zip(c["uncapped"], c["kept"])) for c in want]
        self.assertTrue(any(cut_calls))
        self.assertEqual((cut["cut"], cut["streams"]), (sum(cut_calls) / len(want), sum(u > k for c in want for u, k in zip(c["uncapped"], c["kept"]))))
        for r in self.rows(rep, "Verify routes by N"):
            n = r["what"]
            self.assertEqual((r["slots"], r["unique"], r["up"], r["down"]), (2 * n, n + 1, -(-n // 2) + n, -(-n // 4) + n))
            self.assertAlmostEqual(r["hist"][8], 1 / (n + 1))
        self.assertEqual([r["what"] for r in self.rows(rep, "Verify routes by layer")], [0, 1])
        self.assertIn("Traced: not production times", text)
        self.assertIn("routes complete on both ranks", text)
    def test_versus(self):
        """D, P on one tag, then P, D on another: a pair per tag, and all pooled by time."""
        runs = [Served(self.dir, name, cap=cap, plain=plain) for name, plain, cap in (("1", False, 60), ("2", True, 90), ("3", True, 90), ("4", False, 60))]
        for run, tag in zip(runs, ("g1", "g1", "g2", "g2")):
            run.head["fresh"] = tag
        specs = [run.save() for run in runs]
        with self.assertRaisesRegex(ValueError, "--cut"):
            self.report(*specs, versus=True)
        rep, text = self.report(*specs[::-1], versus=True, cut=60)
        each = self.rows(rep, "The launches")
        self.assertEqual([(r["fresh"], r["place"], r["plain"]) for r in each], [("g1", "first", False), ("g1", "second", True), ("g2", "first", True), ("g2", "second", False)])
        self.assertEqual([r["n"] for r in each if r["plain"]], [8, 8])
        ratios = self.rows(rep, "Plain against")
        self.assertEqual([(r["set"], r["fresh"], r["pairs"]) for r in ratios], [("short", "g1", 1), ("short", "g2", 1), ("short", "all", 2)])
        alone = self.rows(self.report(specs[0])[0], "End to end")[0]["rate"]
        for r in ratios:
            self.assertAlmostEqual(r["rate"], 320, places=1)
            self.assertAlmostEqual(r["ratio"], 320 / alone, places=3)
        self.assertIn("shifted by “g2”", text)
        by_n = self.rows(rep, "Period by N")
        self.assertEqual([(r["n"], r["calls"]) for r in by_n if r["plain"]], [(8, sum(r["calls"] for r in each if r["plain"]))])
        self.assertAlmostEqual(next(r for r in by_n if r["plain"])["period"][0], 25, places=6)
        self.assertEqual(sum(r["calls"] for r in by_n if not r["plain"]), sum(r["calls"] for r in each if not r["plain"]))
        for r in by_n:
            if not r["plain"]:  # the served cycles' time, and 1 ms between two
                self.assertAlmostEqual(r["period"][0], 31 + 2 * r["n"] + 0.5 * r["drafts"], delta=0.05)
        with self.assertRaisesRegex(ValueError, "tag g2: 1 plain launches against 0"):
            self.report(*specs[:3], versus=True, cut=60)

    def test_repeatability(self):
        one, two, three = (Served(self.dir, name, change=change) for name, change in (("A", None), ("B", None), ("C", 20)))
        rep, _ = self.report(one.save(), two.save(), three.save())
        same, changed = self.rows(rep, "Repeatability")
        self.assertEqual((same["calls"], same["mix"], same["change"]), (same["of"], 0, 0))
        self.assertEqual(changed["calls"], 20 - 15)
        self.assertEqual(changed["cycles"][0], 20)

    def test_slow_cycles(self):
        """Three window calls take four times as long; the second launch, of the same schedule, has none."""
        one, two = Served(self.dir, "A", cap=150, stalls=(20, 21, 30)), Served(self.dir, "B", cap=150)
        rep, text = self.report(one.save(), two.save())
        calls = len(self.steady(one))
        self.assertEqual([r["slow"] for r in self.rows(rep, "Cycles")], [3, 3, 0])
        self.assertEqual(sum(r["calls"] for r in self.rows(rep, "Mix by N: short, without")), 2 * calls - 3)
        self.assertEqual(sum(r["slow"] for r in self.rows(rep, "Mix by N: short")), 3)
        steps = {r["what"]: r for r in self.rows(rep, "Steps in N")}
        for what, r in steps.items():
            if what.startswith("N =") and r["before"]:
                self.assertAlmostEqual(r["step"]["value"], 2 * (int(what[4:]) - r["before"]), places=4)
        for bound in steps["per draft row"]["step"].values():
            self.assertAlmostEqual(bound, 0.5, places=4)
        self.assertAlmostEqual(steps["B − A"]["step"]["value"], 0, places=4)
        self.assertIn("(few blocks)", text)

    def test_cut(self):
        """A lower cap ends the window with the call in which the first stream reaches it."""
        run = Served(self.dir, cap=150)
        rep, text = self.report(run.save(), cut=90)
        made = Counter({s["id"]: s["tokens"] - sum(x[batch.ACCEPTED] + 1 for x in s["trace"]) for s in run.streams})
        want = []
        for t, c in enumerate(run.calls):
            made.update({s: m + 1 for s, m in zip(c["live"], c["accepted"])})
            if t > 14 and len(c["live"]) == 8:
                want.append(c)
                if max(made.values()) >= 90:
                    break
        cycles, e2e = self.rows(rep, "Cycles")[0], self.rows(rep, "End to end")[0]
        self.assertLess(len(want), len(self.steady(run)))
        self.assertEqual((cycles["calls"], e2e["tokens"]), (len(want), sum(c["tokens"] for c in want)))
        self.assertAlmostEqual(e2e["s"], sum(c["ms"] + 1 for c in want) / 1e3, places=4)
        self.assertIn("until the first stream has 90 tokens", text)
        runs = [self.report(Served(self.dir, "P", plain=True).save(), cut=cut) for cut in (None, 40)]
        self.assertIn("Plain batched decode", runs[0][1])
        whole, part = (self.rows(rep, "End to end")[0] for rep, _ in runs)
        self.assertAlmostEqual(whole["s"] - part["s"], 20 * 0.025, places=6)  # of 60 steps
        for row in (whole, part):
            self.assertAlmostEqual(row["rate"], 320, places=1)
            self.assertAlmostEqual(row["period"][1], 25, places=6)
    def test_refusals(self):
        def rank_differs(rank, recs):
            recs[3]["trace"][9][batch.ACCEPTED] += rank

        def both_wrong(_, recs):
            recs[3]["trace"][9][batch.OTHERS] += 1

        for edit, why in ((rank_differs, "the ranks differ"), (both_wrong, "line up|add up")):
            with self.subTest(why), self.assertRaisesRegex(ValueError, why):
                batch.launch(Served(self.dir).save(edit=edit))
        run = Served(self.dir, "P")
        spec = run.save()
        log = run.run / "rank0/log"
        log.write_text(log.read_text().replace("max_sequences=8", "max_sequences=9"))
        with self.assertRaisesRegex(ValueError, "a prefill may have run"):
            batch.launch(spec)
        with self.assertRaisesRegex(ValueError, "not pooled"):
            self.report(Served(self.dir, "Q").save(), Served(self.dir, "R", plain=True).save())

    def test_workload_is_fixed(self):
        data = "".join(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n" for c in batch.workload()).encode()
        self.assertEqual(batch.hashlib.sha256(data).hexdigest(), batch.SHA256)


class Cycle(Fixture):
    """Two streams, a joining call and five steady ones of 20 ms. On the GPU, in ms from a cycle's start: the last draft until 1,
    one stream's inputs from 2 to 2.5 (spinning on the hash until 2.4), the other's to 3, forty layers to 11, the head to 12
    (spinning on the gather until 11.5), sampling to 12.5, the index keys to 12.6, then the draft. The sampling is submitted
    with the head, or `apart`, as builds before 2026-12-24 did for every stream but the first.

    Layer 1's rows of the second stream are released at 3.3, 0.1 after the GPU's arrival, or in cycle k at `ready[k]`; None: no wait is encoded. The layer waits
    for an event, by `kind` for a fence, or in one pass for the event and in a second one, beside it, for a fence. `change(rows)` may damage the native rows."""

    def served(self, layers=40, growth=3, prefill=None, kind="event", start=None, apart=False, ready={}, change=None):
        run = self.dir / "served"
        kernels = ["serve", "Slice", "Concatenate", "CustomKernel", "TpAllSum", "SliceUpdate", "gg1_copybfloat16bfloat16", "custom_kernel_leo_x",
                   "tpc_two", "vn_copyuint8uint8", "custom_kernel_leo_sample_max_x"]
        for rank in (0, 1):
            rows, serve, clock = [], [], rank * 123_456

            def at(ms):
                return round((20 * k + ms) * 1e6) + 1_000_000_000 - clock

            def add(name, a, b=None, id=0, bytes=0, aux=0, to=rows, **more):
                to.append(dict(name=name, start_ns=at(a), end_ns=at(a if b is None else b), id=id, bytes=bytes, aux=aux, **more))

            k, n, seq = 0, 0, 0
            for i, name in enumerate(kernels):
                add("gpu_op_name", 0, id=i, op=name)
            for k in range(6):
                def op(ms, name, dispatches=()):
                    add("gpu_op", ms, ms + 0.0005, id=n + 1, bytes=len(dispatches), aux=kernels.index(name))
                    for kernel, grid in dispatches:
                        add("gpu_dispatch", ms, id=n + 1, bytes=1, aux=1, kernel=kernels.index(kernel), grid=grid, tg=[1, 1, 1])

                def buffer(commit, a, b, fence=None, wait=None, sums=0, ops=(), passes=None):
                    nonlocal n, seq
                    for i, one in enumerate(ops):
                        op(commit - 0.02 + 0.001 * i, *one)
                    for _ in range(sums):
                        seq += 1
                        for link in (0, 1 << 32):
                            add("tpc_encode", commit - 0.01, id=link + seq, aux=1)
                            add("tpc_doorbell", b - 0.05 + 0.004 * rank, id=link + seq)
                            add("tpc_post", b - 0.05 + 0.004 * rank, id=link + seq)
                            add("tpc_send_cqe", b - 0.02, id=link + seq)
                            add("tpc_recv_cqe", b - 0.05 + 0.004 * (1 - rank) + (0.003 if link else 0.005), id=link + seq)
                    n += 1
                    if wait:
                        add("gpu_event_wait", commit - 0.005, id=n, bytes=1, aux=wait)
                    if passes:
                        add("gpu_encoder_end", commit - 0.0045, id=n)
                    if fence:
                        add("gpu_fence_wait", commit - (0.0042 if passes else 0.005), id=n, bytes=1, aux=fence)
                    for name in ("gpu_event_signal", "gpu_encoder_end"):
                        add(name, commit - 0.004, id=n)
                    add("gpu_commit", commit - 0.002, commit, id=n, aux=5)
                    add("gpu_command_buffer", a, b, id=n, aux=4)
                    for i, (x, y) in enumerate(passes or [(max(a, done) if wait else a, b)], 1):
                        add("gpu_compute_pass", x, y, id=n, bytes=i, aux=4)

                done = ready.get(k, 3.3) or 2.6
                buffer(1.9, 2, 2.5, fence=1000 + k)
                add("cpu_fence_set", 2.4, id=1000 + k, bytes=1)
                buffer(1.95, 2.3, 3)  # beside the other one's spin until 2.4
                add("engram_hash", 2.1, 2.2)
                add("engram_hash_math", 2.1, 2.11)
                add("engram_hash_advice", 2.11, 2.17, id=2, bytes=48)  # the second table's weights: 48 calls
                for i, (a, b) in enumerate(((2.2, 2.3), (2.3, 2.4), (done - 0.15, done - 0.05), (done + 0.01, done + 0.03))):  # two streams, each layer 1 and 14
                    add("engram_rows", a, b, id=i // 2)
                for tensor, x in enumerate((done - 0.13, done - 0.08)):  # the page probes take 0.02 before each
                    for name, id, bytes, aux in (("advice", tensor, 48, 5), ("pages", 50, 8, 6 - 2 * tensor)):
                        add(f"engram_rows_{name}", x, x + 0.03, id=id, bytes=bytes, aux=aux)
                add("cpu_fence_set" if kind != "event" else "cpu_event_signal", done, id=77, bytes=1)
                add("cpu_event_signal", done - 0.04, id=78, bytes=1)
                for layer in range(layers):
                    ops = [("Slice",), ("Concatenate", [("gg1_copybfloat16bfloat16", [512, 1, 1])] * 2), ("CustomKernel", [("custom_kernel_leo_x", [8, 1, 1])]),
                           ("TpAllSum", [("tpc_two", [8, 1, 1])])]
                    if layer == 20 and k == growth:
                        ops.insert(0, ("SliceUpdate", [("vn_copyuint8uint8", [65536, 1, 1]), ("gg1_copybfloat16bfloat16", [64, 1, 1])]))
                    held = {}
                    if layer == 1 and ready.get(k, 3.3):
                        held = {"event": dict(wait=77), "fence": dict(fence=77), "both": dict(wait=78, fence=77, passes=[(3.26, 3.29), (3.2, 3.4)])}[kind]
                    buffer(2.05 + 0.03 * layer, start if layer == 1 and start else 3 + 0.2 * layer, 3.2 + 0.2 * layer, sums=1, ops=ops, **held)
                sampler = [("CustomKernel", [("custom_kernel_leo_sample_max_x", [8, 1, 1])])]
                buffer(4, 11, 12 if apart else 12.5, fence=2000 + k, ops=sampler)
                add("jaccl_all_gather", 11.1, 11.5)
                add("cpu_fence_set", 11.5, id=2000 + k, bytes=1)
                if apart:
                    buffer(4.1, 12, 12.5, ops=sampler)
                buffer(4.2, 12.5, 12.6)
                buffer(4.5, 12.6, 21, sums=1, ops=[("CustomKernel", [("custom_kernel_leo_x", [8, 1, 1])])])
                for name, us in (("begin", 1200), ("verify", 8800), ("prepare", 2000), ("read", 500), ("settle", 100), ("draft", 0), ("finish", 0)):
                    add(f"serve_spec_model_{name}", 12.6, id=k, bytes=2, aux=us, to=serve)
                add("serve_spec_batch", 0, 12.7, id=k, bytes=2, aux=4 if k else 2, to=serve)
                for request in (7, 8):
                    add("serve_event_send", 12.8, id=k, to=serve, request_id=request)
                if prefill == k:
                    add("serve_prefill_slice", 13, 14, id=k, to=serve)
            add("timeline_start", 0)
            add("timeline_end", 30)
            base = run / f"rank{rank}"
            write(base / "native-timeline.jsonl", change(rows) if change else rows)
            write(base / "serve-timeline.jsonl", serve)
            trace = [[0, 1, 0, 20.0, 2, 2, 1, 10]] + [[5, 4, 1, 20.0, 8, 2, 2, 10]] * 5
            (base / "log").write_text("".join(json.dumps(dict(event="dspark_request", rank=rank, id=i, trace=trace), separators=(",", ":")) + "\n" for i in (7, 8)))
        return run

    def rows(self, rep, title):
        return {r.get("what"): r for r in next(t for t in rep["tables"] if title in t["title"])["rows"]}

    def test_known_cycle(self):
        rep = cycle.report([(self.served(), None)])
        text = cycle.ops.markdown(rep)
        json.dumps(cycle.ops.plain(rep), allow_nan=False)
        self.assertTrue(all(r["tag"] in TAGS for t in rep["tables"] for r in t["rows"]))
        self.assertIn("3 steady cycles of 2 streams", text)
        chain, single = cycle.single.CHAIN, cycle.single
        want = {chain["carried"]: 1, chain["inputs"]: 0.6, chain["verify"]: 8, chain["head"]: 1, chain["draft"]: 7.4, single.SPIN: 0.9,
                single.OTHER: 0.1, "GPU idle: host, begin": 0.2, "GPU idle: host, verify": 0.7, single.QUEUED: 0.1, "**period**": 20}
        apart = cycle.report([(self.served(apart=True), None)])
        for got, want in ((rep, want), (apart, {**want, chain["head"]: 0.5, chain["sampling"]: 0.5})):
            for r in (0, 1):
                self.assertEqual({k: round(v["N 8"][r], 6) for k, v in self.rows(got, "The period").items()}, want)
        parts = [set(self.rows(x, "graph work by layer type")) for x in (rep, apart)]
        self.assertEqual(parts[1] - parts[0], {cycle.PARTS["sampling"]})
        self.waits(rep, "Idle windows", {"head: GPU spins on the gather": 0.5, "head: the gather itself": 0.4, "draft's end to the verify's first GPU work": 1,
                                         "draft's end to layer 0": 2, "draft's end to the verify's first commit": 0.9})
        self.waits(rep, "Engram", {"inputs: GPU spins, whole": 0.4, "inputs: GPU spins while the CPU stream reads rows": 0.2, "inputs: GPU spins while it hashes": 0.1,
                                   "layer 1: rows released, after the GPU's arrival": 0.1, "layer 1: GPU waits before the buffer starts": 0,
                                   "layer 1: GPU waits inside the running buffer": 0.1, "CPU: engram_hash": 0.1, "CPU: engram_hash, of it advice": 0.06})
        self.assertAlmostEqual(self.rows(rep, "Engram")["layer 0: this rank waits for the peer at the first TP sum"]["N 8"][1][0], 0.001, places=6)
        layers = {r["type"]: r["N 81"] for r in next(t for t in rep["tables"] if t["title"] == "GPU time by layer")["rows"]}
        self.assertAlmostEqual(layers["ordinary"][0], 200, places=3)
        links = [r for r in next(t for t in rep["tables"] if t["title"] == "TP sums by link")["rows"]]
        self.assertEqual([r["N 8"] for r in links if r["what"] == "sums per cycle"], [41, 41])
        self.assertEqual([self.rows(rep, "Counts")[what]["N 8"] for what in ("TP sums", "of them in the verify")], [[41, 41], [40, 40]])
        self.assertAlmostEqual(next(r["N 8"] for r in links if r["what"].startswith("distance")), 4, delta=5)

    def waits(self, rep, title, want):
        rows = self.rows(rep, title)
        for what, ms in want.items():
            for r in (0, 1):
                self.assertAlmostEqual(rows[what]["N 8"][r][0], ms, places=6, msg=what)

    def test_bands_runs_and_advice(self):
        """The same run twice, under two set names: classes of our own, that may overlap, per set and pooled."""
        run, clients = self.served(), []
        for name in ("a", "b"):
            clients.append(self.dir / f"{name}.jsonl")
            write(clients[-1], [{}] + [dict(response_id=f"chatcmpl-{i}", set=name, kind="stream") for i in (7, 8)])
        rep = cycle.report([(run, clients[0]), (run, clients[1])], bands=[(8, 8), (5, 9), (20, 30)])
        self.assertEqual({k: (r["n"], round(r["share"], 6)) for k, r in self.rows(rep, "Cycles").items()},
                         {**{f"{s}: N {b}": (3, 0.5) for s in "ab" for b in ("8", "5–9")}, "pooled: N 8": (6, 1), "pooled: N 5–9": (6, 1)})
        self.assertEqual(sum("steady cycles of 2 streams" in n for n in rep["notes"]), 2)
        links = next(t for t in rep["tables"] if t["title"] == "TP sums by link")["rows"]
        self.assertEqual([r["pooled: N 8"] for r in links if r["what"] == "sums per cycle"], [41, 41])
        advice = {r["of"]: r["pooled: N 8"] for r in next(t for t in rep["tables"] if "madvise" in t["title"])["rows"] if "at the hash" in r["what"]}
        for of, value in (("calls per cycle", 48), ("µs per call", 1.25), ("ms per cycle", 0.06)):
            for x in advice[of]:
                self.assertAlmostEqual(x, value, places=6, msg=of)
        with self.assertRaisesRegex(ValueError, "wanted bands"):
            cycle.report([(run, None)], bands=[(20, 30)])

    def test_engram_waits(self):
        """The same release, 0.1 ms after the GPU's arrival: with a fence it spins in the buffer, with a late start it was idle."""
        before, inside = "layer 1: GPU waits before the buffer starts", "layer 1: GPU waits inside the running buffer"
        self.waits(cycle.report([(self.served(kind="fence"), None)]), "Engram", {before: 0, inside: 0.1})
        self.waits(cycle.report([(self.served(start=3.35), None)]), "Engram", {before: 0.1, inside: 0})

    def rows_wait(self, **how):
        """Rank 0's line about layer 1's rows, and the one about what lies around the wait; rank 1's must be the same."""
        rep = cycle.report([(self.served(**how), None)])
        self.assertIn("3 steady cycles", rep["notes"][0])
        out = []
        for title in ("how long the GPU waits for its rows", "what lies around that wait"):
            lines = [r for r in next(t for t in rep["tables"] if title in t["title"])["rows"] if r["what"] == "all: all N"]
            flat = lambda r: {k: [round(x, 4) for x in v] if isinstance(v, list) else round(v, 4) if isinstance(v, float) else v for k, v in r.items() if k not in ("rank", "peer")}
            self.assertEqual(flat(lines[0]), flat(lines[1]))
            out.append(flat(lines[0]))
        return out

    def test_rows_wait(self):
        """Cycles 2 to 4 count. The wait is 0.1 in each, wherever it shows; a cycle without one counts as 0, whether its rows came before the encoding or the arrival."""
        first, around = self.rows_wait()
        self.assertEqual({k: first[k] for k in ("n", "out", "wait", "p50", "p95", "share", "before", "inside", "bare", "again", "beside")},
                         dict(n=3, out=0, wait=0.1, p50=0.1, p95=0.1, share=1, before=0, inside=0.1, bare=0.06, again=0, beside=0))
        self.assertEqual(around, dict(what="all: all N", tag="inference", ready=[1.2] * 3, after=[0.1] * 3, read=0.2, both=0.32, probes=0.04, pages=0.625, later=[0, 3]))
        late = self.rows_wait(start=3.35)[0]
        self.assertEqual([late[k] for k in ("wait", "before", "inside", "again")], [0.1, 0.1, 0, 0.05])
        for kind in ("fence", "both"):  # both: until 3.26 for the event and until 3.3 on the fence, side by side
            self.assertEqual([self.rows_wait(kind=kind)[0][k] for k in ("wait", "before", "inside", "share")], [0.1, 0, 0.1, 1])
        for ready in ({3: None}, {3: 3.0}):
            some, around = self.rows_wait(ready=ready)
            self.assertEqual([some[k] for k in ("n", "out", "wait", "p50", "share")], [3, 0, 0.0667, 0.1, 0.6667], ready)
            self.assertLess(around["after"][0], around["after"][1])
        none = self.rows_wait(ready=dict.fromkeys(range(6)))[0]
        self.assertEqual([none[k] for k in ("n", "wait", "p95", "share", "bare")], [3, 0, 0, 0, 0])
        # A set of the same key before the wait was encoded belongs to an event that is gone.
        stale = lambda rows: rows + [dict(e, start_ns=e["start_ns"] - 1_800_000, end_ns=e["end_ns"] - 1_800_000) for e in rows if e["name"] == "cpu_event_signal" and e["id"] == 77]
        self.assertEqual(self.rows_wait(change=stale), self.rows_wait())

        def together(rows):  # as builds before 2026-12-24: both reads of a stream end before their one release
            for e in [e for e in rows if e["name"] == "engram_rows" and e["id"] == 1 and e["end_ns"] - e["start_ns"] < 30_000]:
                e.update(start_ns=e["start_ns"] - 50_000, end_ns=e["end_ns"] - 50_000)
            return rows

        self.assertEqual(self.rows_wait(change=together)[0], first)

    def test_rows_wait_that_the_trace_does_not_tell(self):
        """In one cycle something is missing or does not fit: it is left out and counted, never taken for one without a wait."""
        def of_cycle_3(rows, name, has={}):  # the first of them in that one of six cycles
            found = [e for e in rows if e["name"] == name and all(e[k] == v for k, v in has.items())]
            return found[3 * (len(found) // 6)]

        def without(name, **has):
            def change(rows):
                gone = of_cycle_3(rows, name, has)
                return [e for e in rows if e is not gone]
            return change

        def later(name, ms, **has):
            def change(rows):
                e = of_cycle_3(rows, name, has)
                e.update(start_ns=e["start_ns"] + round(ms * 1e6), end_ns=e["end_ns"] + round(ms * 1e6))
                return rows
            return change

        def pass_of_layer_1(rows):
            held = of_cycle_3(rows, "gpu_event_wait")["id"]
            return [e for e in rows if not (e["name"] == "gpu_compute_pass" and e["id"] == held)]

        for change, why in ((without("cpu_event_signal", id=77), "a wait without its release"), (without("gpu_event_wait"), "rows after the GPU's arrival, and no wait for them"),
                            (without("engram_rows", id=1), "the row reads are not one per Engram layer"), (without("engram_hash"), "no hash, or no layer, before the rows"),
                            (later("cpu_event_signal", -1.15, id=77), "a wait that no row read of its layer released"), (later("cpu_event_signal", 0.025, id=77), "a pass that ran before its rows were there"),
                            (pass_of_layer_1, "a buffer or a compute pass without its time")):
            with self.subTest(why):
                got = self.rows_wait(change=change)[0]
                self.assertEqual([got[k] for k in ("n", "out", "why", "wait", "share")], [2, 1, f"1 {why}", 0.1, 1])
        got = self.rows_wait(change=lambda rows: [e for e in rows if e["name"] != "gpu_compute_pass"])[0]
        self.assertEqual((got["n"], got["out"], got["why"], "wait" in got), (0, 3, "3 no compute-pass rows", False))

    def test_graph_work(self):
        rep = cycle.report([(self.served(), None)])
        work = self.rows(rep, "graph work by layer type")["ordinary"]
        self.assertEqual([work[k] for k in ("primitives", "slices, views", "dispatches", "Leo kernels", "copies", "automatic barriers")], [4, 1, 4, 2, 2, 4])
        self.assertAlmostEqual(work["mb"], 2 * 1024 / 1e6)
        large = next(t for t in rep["tables"] if "KiB and more" in t["title"])["rows"]
        self.assertEqual([(r["what"], r["op"], r["size"]) for r in large], [("ratio-1 keys and index source", "SliceUpdate, not in place", 0.524288)])
        self.assertAlmostEqual(large[0]["share"], 1 / 3)
        producers = next(t for t in rep["tables"] if "by producer" in t["title"])["rows"]
        self.assertEqual({r["after"] for r in producers}, {"custom_kernel_leo_x"})

    def test_refusals(self):
        self.assertIn("1 steady cycles", cycle.report([(self.served(prefill=3), None)])["notes"][0])  # only one still has both its neighbours
        with self.assertRaisesRegex(ValueError, "no cycle could be taken apart"):
            cycle.report([(self.served(layers=39), None)])
        run = self.served()
        log = run / "rank1/log"
        log.write_text(log.read_text().replace("[5,4,1,20.0,8,2,2,10]]", "[5,4,2,20.0,8,2,2,10]]"))
        with self.assertRaisesRegex(ValueError, "ranks ran different cycles"):
            cycle.report([(run, None)])

    def test_kernels_and_spans(self):
        for op, grid, want in (("g2_copybfloat16bfloat16", [512, 2, 1], (2048, True, False)), ("vn_copyuint8uint8", [1000, 1, 1], (8000, True, False)),
                               ("v_copybfloat16float32", [512, 2, 1], (4096, False, False)), ("ggn4_dynamic_copyfloat32float32", [512, 2, 1], (16384, True, False)),
                               ("s_copyint32int32", [4, 1, 1], (16, True, True)), ("custom_kernel_leo_copy_x", [1, 1, 1], None), ("vv_Multiplyfloat32", [1, 1, 1], None)):
            self.assertEqual(cycle.copied(dict(op=op, grid=grid)), want, op)
        self.assertEqual(cycle.merged([(5, 6), (1, 3), (2, 4)]), [(1, 4), (5, 6)])
        self.assertEqual(cycle.outside(0, 10, [(1, 4), (5, 6), (9, 12)]), [(0, 1), (4, 5), (6, 9)])


class PlainSteps(Fixture):
    """Fourteen batched ticks of a plain launch, the first of seven streams, the others of eight. A step takes 10 ms on the GPU, in ms from the end of the
    last pick: the ids 0.12–0.15; layer 0 0.2–0.5, with rank 0's half of its TP sum out at 0.3 and the peer's there at 0.36, rank 1's at 0.35 and 0.31;
    layer 1 1.05–1.25, its Engram rows there at 1.0; 38 layers of 0.2, each sum 0.01, layer 5 in two passes 0.01 apart; the head until 9; the gather until
    9.39; the pick 9.41–10. A step is built while the one before runs, or, `behind`, just before the GPU needs it, layer 20 too late. In step 7 a kernel runs
    for the first time; step 9 takes 10 ms more. `keys`: the kernel of the index keys' evaluation, 0.02 before the head."""
    NAMES = ["CustomKernel", "TpAllSum", "Slice", "Concatenate", "custom_kernel_leo_x", "tpc_two", "custom_kernel_leo_sample_max_x", "gg1_copybfloat16bfloat16", "custom_kernel_new_y",
             "custom_kernel_v41_pack_kv_exact_1"]
    CUSTOM, SUM, SLICE, JOIN, X, TPC, SAMPLE, COPY, NEW, PACK = range(1, 11)

    def served(self, behind=False, layers=40, early_read=False, passes=True, keys=None):
        client = Served(self.dir, "plain", cap=40, plain=True)
        spec, run = client.save(), self.dir / "plain"
        picked = [1000.0 + 10 * k + 10 * (k > 9) for k in range(15)]
        for rank in (0, 1):
            rows, serve, buffers, sums, k = [], [], itertools.count(1), itertools.count(1), 0

            def add(name, a, b=None, id=0, bytes=0, aux=0, to=rows, **more):
                at = lambda ms: round((picked[k] + ms) * 1e6) - rank * 123_456
                to.append(dict(name=name, start_ns=at(a), end_ns=at(a if b is None else b), id=id, bytes=bytes, aux=aux, **more))

            def buffer(commit, spans, work=(), summed=None, event=None, fence=None, after=()):
                """One evaluation of one buffer. summed: when this rank's half is out and the peer's there. event: what the first pass waits for; fence: what
                the second one spins for, encoded before the work of `after`."""
                i = next(buffers)
                for at, some in ((commit - 0.02, work), (commit - 0.0055, after)):
                    for n, (op, kernels) in enumerate(some):
                        add("gpu_op", at + 0.001 * n, at + 0.001 * n + 0.0005, id=i, bytes=len(kernels), aux=op)
                        for kernel in kernels:
                            add("gpu_dispatch", at + 0.001 * n, id=i, bytes=1, aux=1, kernel=kernel, grid=[512, 1, 1], tg=[1, 1, 1])
                if summed:
                    s, (out, came) = next(sums), summed
                    add("tpc_encode", commit - 0.012, id=s, aux=1)
                    for name, at in (("tpc_doorbell", out), ("tpc_post", out), ("tpc_send_cqe", out + 0.02), ("tpc_recv_cqe", came)):
                        add(name, at, id=s)
                if event:
                    add("gpu_event_wait", commit - 0.011, id=i, bytes=1, aux=event)
                for n, (a, b) in enumerate(spans):
                    if n == 1 and fence:
                        add("gpu_fence_wait", commit - 0.008, id=i, bytes=1, aux=fence)
                    add("gpu_encoder_end", commit - 0.009 + 0.002 * n, id=i)
                    if passes:
                        add("gpu_compute_pass", a, b, id=i, bytes=n + 1, aux=4)
                add("gpu_event_signal", commit - 0.001, id=i)
                add("gpu_commit", commit - 0.0005, commit, id=i, aux=5)
                add("gpu_command_buffer", spans[0][0], spans[-1][1], id=i, aux=4)

            for i, name in enumerate(self.NAMES, 1):
                add("gpu_op_name", 0, id=i, op=name)
            for k in range(14):
                more, size = 10 * (k == 9), 7 if k == 0 else 8
                begin, end = (0.05, 6.0 + more) if behind else (-9.8, -1.65)
                buffer(begin + 0.05, [(0.12, 0.15)])
                add("engram_hash", 0.05, 0.3)
                add("engram_hash_math", 0.05, 0.1)
                for table, (a, b) in enumerate(((0.3, 0.99), (1.0, 1.09))):
                    add("engram_rows", a, b, id=8)
                    add("engram_rows_advice", a, a + 0.05, bytes=8)
                    add("cpu_event_signal", b + 0.01, id=1000 + 10 * k + table, bytes=1)
                for n in range(layers):
                    a, b = (0.2, 0.5) if n == 0 else (1.05, 1.25) if n == 1 else (0.85 + 0.2 * n + more * (n > 3), 1.05 + 0.2 * n + more * (n >= 3))
                    commit = 0.12 + 0.02 * n + (4.38 + more) * (n >= 20) if behind else -9.5 + 0.15 * n
                    if behind and n == 20:  # the GPU has run dry for 0.05
                        self.assertAlmostEqual(commit, a + 0.05)
                        a += 0.06
                    buffer(commit, [(a, b - 0.11), (b - 0.1, b)] if n == 5 else [(a, b)],
                           [(self.SLICE, []), (self.JOIN, [self.COPY]), (self.CUSTOM, [self.NEW if k == 7 and n == 3 else self.X]), (self.SUM, [self.TPC])],
                           ((0.3, 0.36), (0.35, 0.31))[rank] if n == 0 else (b - 0.05, b - 0.04), {1: 1000 + 10 * k, 14: 1001 + 10 * k}.get(n))
                if keys:
                    buffer(end - 1, [(8.85 + more, 8.87 + more)], [(self.CUSTOM, [keys])])
                buffer(end - 0.1, [(8.85 + 0.02 * bool(keys) + more, 9 + more), (9 + more, 9.4 + more), (9.41 + more, 10 + more)], [(self.CUSTOM, [self.X])], fence=2000 + k,
                       after=[(self.CUSTOM, [self.SAMPLE])])
                add("jaccl_all_gather", 9.1 + more + 0.05 * rank, 9.385 + more)
                add("cpu_fence_set", 9.39 + more, id=2000 + k, bytes=1)
                for name, a, b in (("model", begin, end), ("build", begin, end - 0.2), ("pick_build", end - 0.2, end - 0.1), ("submit", end - 0.1, end)):
                    add(f"serve_batch_{name}", a, b, id=k, bytes=size, to=serve)
                read = -0.5 if early_read and k == 5 else max(end, 0.02)
                for q in range(size):
                    add("serve_pick_read", read if q else end, read, id=k, to=serve)
                    add("serve_event_send", read, id=k, to=serve, request_id=q + 1)
            rows.append(dict(rows[0], name="timeline_start"))
            rows.append(dict(rows[-2], name="timeline_end", aux=0))
            write(run / f"rank{rank}/native-timeline.jsonl", rows)
            write(run / f"rank{rank}/serve-timeline.jsonl", serve)
        return run, spec.rsplit(":", 1)[1]

    def table(self, rep, title):
        return next(t for t in rep["tables"] if title in t["title"])["rows"]

    def rows(self, rep, title, column="short"):
        return {r["what"]: r[column] for r in self.table(rep, title)}

    def near(self, got, want):
        self.assertEqual({k: [round(x, 4) for x in got[k]] for k in want}, {k: list(v) for k, v in want.items()})

    def test_known_step(self):
        rep = cycle.report([self.served()])
        text = cycle.ops.markdown(rep)
        json.dumps(cycle.ops.plain(rep), allow_nan=False)
        self.assertTrue(all(r["tag"] in TAGS for t in rep["tables"] for r in t["rows"]))
        self.assertIn("11 steady steps of 8 streams on both ranks; 1 with a kernel's first use and 1 other slow ones are not in the means", text)
        step, spin, idle = cycle.STEP, cycle.SPINS, cycle.WAITS
        got = self.rows(rep, "The period, ms")
        want = {step["inputs"]: (0.03,) * 2, step["verify"]: (7.64, 7.7), step["head"]: (0.16,) * 2, step["pick"]: (0.59,) * 2, cycle.SUMS: (0.39,) * 2,
                spin + "the logits' gather": (0.39,) * 2, idle + "Engram's rows": (0.5,) * 2, cycle.RELEASED: (0.05,) * 2, cycle.single.QUEUED: (0.17,) * 2,
                cycle.BETWEEN: (0.02,) * 2, "**period**": (10,) * 2}
        self.near(got, want)
        self.assertEqual((round(got[cycle.FIRST_SUM][0], 4), set(got) - set(want)), (0.06, {cycle.FIRST_SUM}))
        steps = {r["what"]: r for r in self.table(rep, "Steps")}
        self.near({"kept": steps["GPU of rank 0: from pick to pick"]["ms"], "all": steps["GPU of rank 0, with the steps left out"]["ms"]}, {"kept": (10, 10, 10), "all": (10.9091, 10, 15)})
        client = steps["client: from burst to burst, without the slow ones"]
        self.assertAlmostEqual(client["against"], 10 / 25 - 1, places=3)
        self.assertEqual([(r["tick"], r["why"]) for r in self.table(rep, "Steps left out")],
                         [(7, "first use of custom_kernel_new_y"), (9, "slow")])
        self.assertEqual([(r["over"], round(r["by"], 4)) for r in self.table(rep, "Steps left out")[1:]], [(step["verify"], 10)])
        # What rests on spins, on the transport's proxy or on both ranks' clocks is inference; stamps of the rank's own passes, buffers and tasks are direct.
        tags = lambda title: {tag: {r["what"] for r in self.table(rep, title) if r["tag"] == tag} for tag in ("direct", "inference")}
        self.assertEqual(tags("The period, ms"), {
            "direct": {"GPU idle: committed, its wait released, not started", "GPU idle: in a running buffer, between or behind its passes", "GPU idle: committed, not started", "**period**"},
            "inference": {"GPU works: ids and Engram hash inputs", "GPU works: layers", "GPU works: head", "GPU works: pick", "GPU spins for the peer: the step's first TP sum",
                          "GPU spins for the peer: its other TP sums", "GPU spins for the logits' gather", "GPU idle: committed, waits for Engram's rows"}})
        self.assertEqual(tags("What the GPU waits for"), {
            "direct": {"GPU runs a compute pass, working or spinning", "GPU idle, whatever for", "of it with nothing committed: the host is late"},
            "inference": {"GPU works: a pass less its seen spins", "GPU spins for the peer, first sum", "GPU spins for the peer, other sums", "GPU waits for Engram, spinning or idle",
                          "GPU waits for the gather, spinning or idle"}})
        self.assertEqual(tags("Waiting for the other Mac"), {
            "direct": {"the logits' gather: from its call to its result"},
            "inference": {"the first TP sum: the GPU spins", "the other TP sums: the GPU spins", "the first TP sum: of it before the peer's half was out",
                          "the other TP sums: of it before the peer's half was out", "the logits' gather: of it before the peer called too", "± of the ranks' common clock"}})
        self.assertEqual(tags("when what happens")["inference"], {"proxy: this rank's half of the first TP sum is out", "proxy: the peer's half of it is there"})
        self.assertTrue(all(what.startswith("CPU: ") for what in tags("Engram: the CPU")["direct"]))
        self.assertEqual(cycle.step_tag("GPU works: layers (second buffer)"), "inference")
        passes = self.rows(rep, "What the GPU waits for")["GPU runs a compute pass, working or spinning"]
        self.assertEqual([round(x[2], 4) for x in passes], [9.26, 9.26])

    def test_waits_and_parts(self):
        rep = cycle.report([self.served()])
        where = {r["what"]: r for r in self.table(rep, "where in the step")}
        self.near({k: r["by0"] for k, r in where.items()}, {"before layer 0": (0.03, 0, 0, 0, 0.17), "window only": (0.24, 0.06, 0, 0, 0), "window only, Engram": (0.19, 0.01, 0.5, 0, 0.05),
                                                            "gather": (0.01, 0, 0.39, 0, 0), "pick": (0.59, 0, 0, 0, 0.01), "**the period**": (8.42, 0.45, 0.89, 0, 0.24)})
        self.near(self.rows(rep, "Between two steps: from"), {cycle.STEP["inputs"]: (0.03, 0.03), cycle.single.QUEUED: (0.17, 0.17), "**in all**": (0.2, 0.2)})
        first = lambda title, r: {k: [x[r][2]] for k, x in self.rows(rep, title).items() if x}
        for r, waits in ((0, (0.06, 0.05)), (1, (0, 0))):
            self.near(first("Waiting for the other Mac", r), {
                "the first TP sum: the GPU spins": waits[:1], "the first TP sum: of it before the peer's half was out": waits[1:], "the other TP sums: the GPU spins": (0.39,),
                "the other TP sums: of it before the peer's half was out": (0,), "the logits' gather: of it before the peer called too": ((0.05,), (0,))[r],
                "± of the ranks' common clock": (0.01,)})
        self.near(first("when what happens", 0), {
            "host: the tick that builds the step begins": (-9.8,), "host: it has read the first stream's last pick": (0.02,), "CPU stream: Engram's hash begins": (0.05,),
            "CPU stream: the rows of layer 14 are there": (1.09,), "proxy: the peer's half of it is there": (0.36,), "GPU: layer 1 begins": (1.05,), "GPU: layer 14 begins": (3.65,)})
        self.near(first("Engram: the CPU", 1), {"layer 1: rows released, after the GPU's arrival": (0.5,), "layer 14: rows released, after the GPU's arrival": (-2.55,), "CPU: engram_hash": (0.25,)})
        self.near(self.rows(rep, "Host and CPU"), {"host: builds the step": (7.95,) * 2, "host: reads the last step's pick": (1.67,) * 2, f"host: {cycle.REST}": (0.18,) * 2})
        self.near(self.rows(rep, "Counts per step"), {"dispatches": (122,) * 2, "command buffers committed": (42,) * 2, "encoders": (45,) * 2, "TP sums": (40,) * 2,
                                                      "buffers committed after the GPU had run dry": (0,) * 2})
        parts = {r["what"]: r for r in self.table(rep, "graph work by layer type")}
        self.assertEqual([parts[k]["Leo kernels"] for k in ("ordinary", "head and gather", "pick")], [2, 1, 1])
        self.near(first("Is the host late", 0), {"the same, layer 0's first buffer": (9.65,)})

    def test_index_keys(self):
        """Queued behind the layers, the index keys are named as the step's work before the head: packed there, or only copied into the cache where a layer had
        packed them for the streams that score theirs."""
        works = cycle.STEP["keys"]
        for kernel in (self.PACK, self.COPY):
            rep = cycle.report([self.served(keys=kernel)])
            self.near(self.rows(rep, "The period, ms"), {works: (0.02,) * 2, cycle.STEP["head"]: (0.14,) * 2, "**period**": (10,) * 2})
            self.near({r["what"]: r["by0"] for r in self.table(rep, "where in the step")}, {"index keys, before the head": (0.02, 0, 0, 0, 0), "**the period**": (8.42, 0.45, 0.89, 0, 0.24)})
            keys = next(r for r in self.table(rep, "graph work by layer type") if r["what"] == "index keys")
            self.assertEqual((keys["dispatches"], keys["command buffers"]), (1, 1))
            self.assertEqual(next(r["tag"] for r in self.table(rep, "The period, ms") if r["what"] == works), "inference")
    def test_late_host(self):
        rep = cycle.report([self.served(behind=True)])
        self.near(self.rows(rep, "The period, ms"), {"GPU idle: host, builds the step": (0.1, 0.1), f"GPU idle: host, {cycle.REST}": (0.05, 0.05), cycle.single.QUEUED: (0.08, 0.08)})
        self.near(self.rows(rep, "Counts per step"), {"buffers committed after the GPU had run dry": (2, 2)})

    def test_refusals(self):
        for change, why in ((dict(layers=39), "could not be taken apart"), (dict(early_read=True), "the steps are not the ticks'"), (dict(passes=False), "LEO_TIMELINE_PASSES=1")):
            with self.subTest(why), self.assertRaisesRegex(ValueError, why):
                cycle.report([self.served(**change)])
        run, client = self.served()
        serve = run / "rank1/serve-timeline.jsonl"
        kept = serve.read_text()
        serve.write_text(kept.replace('"serve_batch_submit"', '"serve_x"', 1))
        with self.assertRaisesRegex(ValueError, "different batched steps"):
            cycle.report([(run, client)])
        with self.assertRaisesRegex(ValueError, "no --bands"):
            cycle.report([(run, client)], bands=[(8, 8)])

class Client(Fixture):
    def test_cohorts(self):
        """Against a server that emits two tokens every 3 ms: the primer comes first, the first stream's end closes the rest."""
        ids, bodies = itertools.count(1), []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                bodies.append(body)
                rid = f"chatcmpl-{next(ids)}"

                def put(x):
                    data = b"data: " + (x if isinstance(x, bytes) else json.dumps(dict(x, id=rid)).encode()) + b"\n\n"
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))

                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    for i in range(body["max_tokens"] * (20 if body["messages"][0]["content"][-1] in "1234567" else 1)):
                        if i % 2 == 0:
                            time.sleep(0.003)
                        put(dict(choices=[dict(delta=dict(content=f"t{i}"))]))
                    put(dict(choices=[dict(delta={}, finish_reason="length")]))
                    put(dict(choices=[], usage=dict(completion_tokens=body["max_tokens"])))
                    put(b"[DONE]")
                    self.wfile.write(b"0\r\n\r\n")
                except OSError:
                    pass  # the client hung up
                self.close_connection = True

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        # Prompts ending in 1-7 run 20 times as long as their cap.
        cases = [dict(id="p", set="long", arrival=None, seed=0, content="prefix")]
        cases += [dict(id=f"s{i}", set="long", arrival=i, seed=i, content=f"prefix {i}") for i in range(8)]
        write(self.dir / "w.jsonl", cases)
        batch.run(argparse.Namespace(workload=self.dir / "w.jsonl", out=self.dir / "c.jsonl", url=f"http://127.0.0.1:{server.server_port}", sets="long",
                                     cap=40, spacing_ms=1.0, pause_s=0.02, fresh="new"))
        head, *rows = batch.ops.jsonl(self.dir / "c.jsonl")
        self.assertEqual((head["cap"], head["fresh"], [r["kind"] for r in rows]), (40, "new", ["warmup"] * 2 + ["primer"] + ["stream"] * 8))
        rows, sent = rows[2:], [r["sent_ms"] for r in rows]
        self.assertEqual([r["finish"] for r in rows], ["length", "length"] + ["cancelled"] * 7)
        self.assertEqual((len(rows[1]["stamps_ms"]), len(rows[1]["chain"])), (40, 1))
        said = [b["messages"][0]["content"] for b in bodies[2:]]  # the server's threads may note the streams' requests in another order than they were sent
        self.assertEqual((said[0], sorted(said[1:])), ("Document index: new.\n\nprefix", [f"Document index: new.\n\nprefix {i}" for i in range(8)]))
        self.assertEqual({b["seed"] - bodies[2]["seed"] for b in bodies[2:]}, set(range(8)))
        self.assertNotEqual(bodies[2]["seed"], 0)
        self.assertTrue(all(b["reasoning_effort"] == "high" and b["top_p"] == 0.95 and "temperature" not in b for b in bodies))
        self.assertEqual(sent, sorted(sent))

if __name__ == "__main__":
    unittest.main()
