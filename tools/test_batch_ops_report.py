#!/usr/bin/env python3
"""Tests of tools/batch-ops-report.py on a synthetic run with known answers. No GPU, ranks or real traces.
Run: python3 -m unittest discover -s tools -p 'test_*.py'"""
import importlib.util
import json
import os
import random
import re
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

spec = importlib.util.spec_from_file_location("batch_ops_report", Path(__file__).with_name("batch-ops-report.py"))
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

ROUNDS = 16
BLOCKS = {16: [2] * 8, 17: [3] + [2] * 7, 20: [6] + [2] * 7, 24: [6, 6] + [2] * 6}
MS = 1_000_000


def binding(name, shape, dtype, size, origin="leaf"):
    return {"name": name, "shape": shape, "dtype": dtype, "bytes": size, "from": origin}


def census(n):
    """One layer: wq_b, on tiles of eight rows at 16 and on one matmul from 17; the sum of its rows; a cast before both."""
    base = dict(layer=3, stage="", part=0, grid=[64, 1, 1], threadgroup=[64, 1, 1], native=[], native_members=[], merge_from=None, ignored_outputs=[])
    x, w, y = binding("x", [n, 1280], "BF16", n * 2560, "earlier"), binding("w", [4096, 320], "U32", 5_242_880), binding("y", [n, 4096], "BF16", n * 8192, "op:0")
    chunks, kernel = (2, "leo_tile_wqb_rope") if n == 16 else (1, "mlx_quantized_matmul")
    cast = {"key": f"native:{kernel}#0#x", "op": "native:wq_b#x", "views": False, "ops": {"AsType": [1, n * 2560, 0], "Slice": [2, 100, 1]}}
    rows = [dict(base, ord=i, key=f"{kernel}#{i}", op="wq_b", role="wq_b", kernel=kernel, inputs=[x, w], outputs=[y], groups=[cast] if i == 0 else [], after=[])
            for i in range(chunks)]
    rows.append(dict(base, ord=chunks, key="sum_partial#0", op="attn sum", role="attn sum", kernel="sum_partial", inputs=[y], outputs=[y], groups=[],
                     after=list(range(chunks)), merge_from=chunks - 1))
    rows.append(dict(base, ord=chunks + 1, key="gate#0", op="gate", role="gate", kernel="gate", inputs=[x], outputs=[y], groups=[], after=[]))
    return rows


class Batch(unittest.TestCase):
    # (rows, arm, key, rank, round): µs that this window takes longer.
    SPIKES = {}
    # (rows, arm, key, rank, round) of windows in which a chain ran its last call only.
    SHORT = ()

    def dispatched(self, name, calls):
        """The kernels of an isolated chain (1: work, 3: a copy stub; the first call has no link), or some of a block."""
        if name in ("iso", "iso-variant", "moe-up"):
            return ([1, 3] * calls)[:-1]
        if name == "moe-link":
            return [3] * (calls - 1)
        if name in ("union", "twice"):  # with an empty dispatch (5) for every copy, or without
            return ([3, 5] if name == "twice" else [3]) * calls + [1]
        return [3] * calls if name in report.COPIES else [1] * calls if name in report.CONTROLS else [1, 2, 2, 4]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir, rng = Path(tmp.name), random.Random(3)
        for rank in (0, 1):
            rows, spans, at = [], [], 0
            head = dict(event="probe_batch-ops", rank=rank)
            for n, widths in BLOCKS.items():
                tags = {"pass": "verify", "cut": str(n), "n": n, "streams": 8, "widths": widths, "draft_rows": 12, "depths": [5] + [1] * 7}
                rows += [dict(head, kind="census", **tags, **c) for c in census(n)]
                rows += [dict(head, kind="routes", **tags, layer=layer, rows=n, distinct=40 + layer, experts_by_rows={"1": 30, "3": 10 + layer}, up_items=50,
                              down_items=40 + layer, ids=[0] * 6 * n) for layer in (0, 2)]
                rows.append(dict(head, kind="closure", **tags, sets=["a", "b"], outside={}, twice=[]))
                # wq_b: 100 µs + 5 per row on the tiles, 40 + 6 per row on the matmul. The sum: 20 + 1 per row, half of it waiting.
                wq_b, total = (100 + 5 * n if n == 16 else 40 + 6 * n), 20 + n
                full = 10_000 + 100 * n
                arms = [("full", "", full, 0, 0), *(("repeat", k, full, 0, 0) for k in ("", "1", "2")),
                        ("natives", "", full - 30, 5, 1), ("loo", "wq_b", full - wq_b, 2, 9), ("group-loo", "native:wq_b#x", full - 7, 1, 1),
                        ("loo", "attn sum", full - total, 1, 1), ("sum-unit", "attn sum", full - total / 2, 1, 0),
                        ("loo-set", "a", full - 300, 2, 4), ("loo-set", "b", full - 200, 2, 4), ("loo-set", "union", full - 540, 4, 8),
                        ("twice", "before", full - 532, 4, 8), ("twice", "beside", full - 538, 4, 8),
                        ("separate", "wq_b+attn sum", 5000, 1, 3), ("merge", "wq_b+attn sum", 4998, 1, 3),
                        ("iso", "wq_b", 900, 2, 0), ("iso-links", "wq_b", 100, 1, 0), ("stub-chain", "wq_b", 60, 2, 10), ("stub-tiny", "wq_b", 40, 2, 0),
                        ("stub-tiny", "gate", 60, 10, 0),
                        ("roof", "wq_b", 600, 2, None), ("fingerprint", "read", 640, 32, 0),
                        ("variant", "wq_b/two", full - 4, 1, 0), ("iso-variant", "wq_b/two", 880, 2, 0)]
                # Two layers. A chain: 100 per link pair, 10 per row, 4 per distinct expert and 3 per further pass.
                if n == 24:
                    for m, kind, u, p in ((16, "min-p", 50, 52), (16, "max-p", 60, 70), (16, "min-repeat", 64, 65), (16, "trim", 55, 61),
                                          (20, "min-p", 60, 66), (20, "max-p", 70, 90), (24, "all", 72, 95)):
                        key = f"n{m}:{kind}"
                        rows.append(dict(head, kind="moe_subset", arm="moe-up", key=key, rows=m, layers=[0, 2], distinct=[u - 1, u + 1], passes=[p, p], subset=[], **tags))
                        arms.append(("moe-up", key, 100 + 10 * m + 4 * u + 3 * (p - u), 2, None))
                    arms.append(("moe-link", "up", 100, 2, None))
                for name, key, us, count, copied in arms:
                    row = dict(head, kind="time", arm=name, key=key, members=None, layers=[3], setting="32:512", occurrences=count, digest_ok=True,
                               bytes=6_000_000 if name == "roof" else None, copied_bytes=copied and copied * 1_000_000, **tags)
                    windows = []
                    late = [self.SPIKES.get((n, name, key, rank, i), 0) for i in range(ROUNDS)]
                    for i in range(ROUNDS):  # the GPU is busy 1 ms less than the wall
                        at += 40 * MS
                        busy = round((us + late[i] - (1000 if us > 1000 else 0) + rng.gauss(0, 0.5)) * 1000)
                        windows.append([at, at + 30 * MS])
                        ran = [1] if (n, name, key, rank, i) in self.SHORT else self.dispatched("union" if key == "union" else name, count)
                        spans.append((at + 1000, at + 1000 + busy, ran))
                    rows.append(dict(row, trace=1, round=list(range(ROUNDS)), window_ns=windows, wall_us=[us + 5 * rank + rng.gauss(0, 0.5) + x for x in late]))
            rows.append(dict(head, kind="snapshot", set="16k", cases=list("abcdefgh"), pos=[16000] * 8, cycle=41, uncapped=[6] * 8, next_depth=[1] * 8))
            rows.append(dict(head, kind="end", completed=ROUNDS, planned=ROUNDS, cycle_blocks=0))
            self.write(rank, "probe-batch-ops.jsonl", rows)
            name = lambda i, kernel: dict(name="gpu_op_name", start_ns=1, end_ns=1, id=i, op=kernel)
            trace = [dict(name="timeline_start", start_ns=1, end_ns=1), name(1, "custom_kernel_leo_tile"), name(2, "copyuint8"),
                     name(3, "custom_kernel_probe_copy_1_1"), name(4, "custom_kernel_gate_7"), name(5, "custom_kernel_probe_empty_1")]
            for i, (a, b, ran) in enumerate(spans):
                trace.append(dict(name="gpu_command_buffer", start_ns=a, end_ns=b, id=i))
                trace += [dict(name="gpu_dispatch", start_ns=a, end_ns=a, id=i, kernel=k, grid=[1, 1, 1], tg=[1, 1, 1], aux=int(k > 1)) for k in ran]
            trace.append(dict(name="timeline_end", start_ns=at + 1, end_ns=at + 1))
            self.write(rank, "native-timeline.jsonl", [{"name": x["name"], "id": 0, "bytes": 0, "aux": 0, **x} for x in trace])
            (self.run_dir / f"rank{rank}" / "log").write_text("2026-12-23T00:00:00.000001Z  INFO first line\n")
            self.seconds = at / 1e9
        ranks = [{"rank": r, "pid": 70 + r} for r in (0, 1)]
        (self.run_dir / "status.json").write_text(json.dumps({"launcher_pid": 60, "ranks": ranks}))
        self.cpu = [self.top(rank, 2.0) for rank in (0, 1)]

    def top(self, rank, cores, during=None):
        """A `top` log of a sample per second around the launch: the rank takes 1.5 cores, the sampler 0.1, others `cores` (`during`: in the timed rounds)."""
        begin = datetime.fromisoformat("2026-12-23T00:00:00+00:00").timestamp()
        text = "Processes: 9 total\n2026/12/22 00:00:00\nCPU usage: 1.0% user, 1.0% sys, 98.0% idle\n\nPID    COMMAND          %CPU\n1 launchd 0.0\n"
        for s in range(-20, int(self.seconds) + 20):
            other = during if during is not None and 0 <= s <= self.seconds else cores
            idle = 100 - (other + 1.6) / os.cpu_count() * 100
            rows = [(70 + rank, "leo", 150.0), (99, "top", 10.0), (8, "other app", other * 40), (9, "leo", 5.0)]
            text += (f"Processes: 9 total\n{datetime.fromtimestamp(begin + s):%Y/%m/%d %H:%M:%S}\nCPU usage: 1.0% user, 1.0% sys, {idle:.4f}% idle\n\nPID    COMMAND          %CPU\n"
                     + "".join(f"{pid:<6} {name:<16} {cpu:.1f} \n" for pid, name, cpu in rows))
        path = self.run_dir / f"cpu-{rank}-{cores}-{during}.txt"
        path.write_text(text)
        return path

    def write(self, rank, name, rows):
        path = self.run_dir / f"rank{rank}" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def tables(self, rep):
        json.dumps(report.ops.plain(rep), allow_nan=False)
        self.text = report.ops.markdown(rep)
        return {t["title"]: t["rows"] for t in rep["tables"]}

    def near(self, e, us, delta=1.0):
        self.assertAlmostEqual(e["mean"], us, delta=delta)

    def test_gate(self):
        good = report.batch(self.run_dir, self.cpu)
        self.assertTrue(good["accepted"] and good["notes"][0].startswith("**Gate: accepted**"))
        self.assertIn("Sets, and closure", self.tables(good))

        def refused(change=lambda run: None, cpu=self.cpu, cores=None):
            run = report.Batch(self.run_dir)
            change(run)
            return [(x["what"].split(",")[0].split(" (")[0], x["rank"], x["block"] and x["block"][:9]) for x in report.gate(run, cpu, cores) if x["ok"] != "yes"]
        self.assertEqual(refused(), [])
        full = (("verify", "20"), "full", "")

        def idle(run):  # the median over the four arms' windows, not one arm's
            for a in run.arms:
                if a[0] == full[0] and a[1] in ("full", "repeat") and a[2] != "2":
                    for x in run.gpu[1][a].values():
                        x["idle"] = 1001.0
        self.assertEqual(refused(idle), [("GPU idle in the untouched blocks", 1, "verify 20")])

        def apart(us):  # one arm by `us`: 3/4 of it from the common mean, whose limit is 250 µs at 11 ms
            return lambda run: run.series["busy"][0].update({full: {n: v + us for n, v in run.series["busy"][0][full].items()}})
        self.assertEqual(refused(apart(320)), [])
        self.assertEqual(refused(apart(350)), [("A/A: one reference's mean from all four's", 0, "verify 20")])
        self.assertEqual(refused(lambda run: run.arms.pop(full)), [("untouched arms", None, "verify 20")])

        what = "other processes' CPU in the timed rounds"
        self.assertEqual(refused(cpu=None), [(what, 0, None), (what, 1, None)])
        self.assertEqual(refused(cpu=[self.cpu[0], self.top(1, 0.5, 4.1)]), [(what, 1, None)])
        busy = [self.cpu[0], self.top(1, 0.5, 3.1)]
        self.assertEqual(refused(cpu=busy), [])
        self.assertEqual(refused(cpu=busy, cores=3.0), [(what, 1, None)])

        def levels(run):  # nothing to set against the untouched blocks
            run.arms = {a: x for a, x in run.arms.items() if a[1] in ("full", "repeat")}
        self.assertEqual(refused(levels, busy), [(what, 1, None)])
        limits = lambda rep: {x["limit"] for x in self.tables(rep)["Gate"] if x["what"].startswith(what)}
        between = report.batch(self.run_dir, busy)
        self.assertTrue(between["accepted"] and "no level of a whole block" in between["notes"][0])
        self.assertEqual(limits(between), {"≤ 4 (arms alternate in one process)"})
        self.assertNotIn("no level", good["notes"][0])
        self.assertEqual(refused(cpu=[self.top(0, 9.0, 2.9), self.cpu[1]]), [])  # busy only before and after
        run, cores = report.Batch(self.run_dir), os.cpu_count()
        for count, others in ((cores, 2.0), (2 * cores, 5.6)):  # the rank and the sampler take 1.6 on either Mac
            got = report.foreign_cpu(self.cpu[0], {60, 70}, *report.timed_rounds(run, 0), count)
            self.assertAlmostEqual(got[0], others, delta=0.01)
        empty = self.run_dir / "none.txt"
        empty.write_text("")
        self.assertEqual(refused(cpu=[empty, self.cpu[1]]), [(what, 0, None)])

        bare = report.batch(self.run_dir)
        self.assertFalse(bare["accepted"])
        self.assertEqual([t["title"] for t in bare["tables"]], ["Gate", "Flagged windows"])
        self.assertIn("**Gate: refused** (2 of ", bare["notes"][0])

    def test_ops(self):
        tables = self.tables(report.batch(self.run_dir, self.cpu))
        row = lambda title, **want: next(r for r in tables[title] if all(r.get(k) == v for k, v in want.items()))
        sixteen = "verify 16 (2-2-2-2-2-2-2-2)"
        for r in (0, 1):
            work = row(f"{sixteen}: work in place", key="wq_b")
            self.near(work[f"busy{r}"], 180)
            closed = row("Sets, and closure", block=sixteen, what="**E = block − union − Σ (block − set)**")
            self.near(closed[f"busy{r}"], 40, 2)
            self.near(closed[f"wall{r}"], 40, 2)
        self.assertEqual(work["kernels"], "leo_tile_wqb_rope ×2")
        exchange = row("TP sums", block=sixteen, what="exchange: real − unit")
        self.near(exchange["wall0"], 18)
        self.near(row("TP sums", block=sixteen, what="staging and add over a copy: unit − stub")["busy0"], 18)
        self.near(row("Boundaries", block=sixteen)["busy1"], 2)
        alone = row("Alone, and the controls", block=sixteen, what="alone, links taken off")
        self.near(alone["wall0"], 800)
        self.assertAlmostEqual(alone["each"], 400, delta=1)
        self.assertAlmostEqual(row("Alone, and the controls", block=sixteen, what="roof")["ratio"], 0.75, delta=0.01)
        self.assertAlmostEqual(row("Alone, and the controls", block=sixteen, what="its stubs' copying")["gbs"], 500, delta=50)

        price = {x["what"]: x for x in tables["What a dispatch costs"] if x["block"] == sixteen}
        before, beside, step = price["before its copy, which waits for it"], price["beside its copy"], price["before − beside: the step alone"]
        for r in (0, 1):
            self.near(before[f"busy{r}"], 2, 0.2)
            self.near(beside[f"wall{r}"], 0.5, 0.2)
            self.near(step[f"busy{r}"], 1.5, 0.2)
        self.assertEqual((before["added"], before["barriers"], before["buffers"], before["refused"]), (4, "4 / 4", "0 / 0", None))
        self.assertAlmostEqual(before["whole"], 8, delta=0.8)
        chains, union = (x for x in tables["What a dependent step costs"] if x["block"] == sixteen)
        self.assertEqual(chains["what"], "a tiny copy in a chain: the slope over 2 chains of 2 to 10")
        for r in (0, 1):  # 40 µs with two copies, 60 with ten
            self.near(chains[f"busy{r}"], 2.5, 0.2)
            self.near(chains[f"wall{r}"], 2.5, 0.2)
        self.assertEqual(union["what"], "the union by its 4 barriers, its copying and waits included")
        self.near(union["busy1"], (11_600 - 540 - 1000) / 4)
        for what, us in (("in place − the block", -4), ("alone − production's kernel alone", -20)):
            self.near(row("Other kernels at the same rows", block=sixteen, name="two", what=what)["busy1"], us)
        self.near(row("Grouped MoE alone, on subsets of the rows", n=16, kind="min-p")["busy0"], 160 + 200 + 6)
        moe = row("Grouped MoE: time per distinct expert and per further pass", key="moe-up")
        for r in (0, 1):
            self.near(moe[f"f{r}"], 4, 0.1)
            self.near(moe[f"r{r}"], 3, 0.1)
            self.assertRegex(moe[f"miss{r}"], r"^16: [+-]0\.[0-2]$")

        lines = {(x["key"], x["at"]): x for x in tables["verify, by verify rows: fixed and per row, within a band"]}
        # No line crosses the switch at 17; the sum runs one kernel throughout.
        self.assertNotIn("b0", lines["wq_b", "16"])
        matmul, sums = lines["wq_b", "17, 20, 24"], lines["attn sum", "16, 17, 20, 24"]
        for r in (0, 1):
            self.near(matmul[f"b{r}"], 6, 0.3)
            self.near(matmul[f"a{r}"], 40, 6)
            self.near(sums[f"b{r}"], 1, 0.3)
            self.assertLess(matmul[f"off{r}"], 1)
        levels = tables["verify, by verify rows: levels"]
        self.assertEqual([x["key"] for x in levels][:3], ["**the block**", "union", "a"])
        self.assertEqual(next(x["calls"] for x in levels if x["key"] == "wq_b"), "2 / 1 / 1 / 1")
        self.assertIn("the GPU was idle for 0 µs on rank 0 and 0 on rank 1", self.text)
        self.assertAlmostEqual(row("verify, by verify rows: steps", key="attn sum")["share0"], 1, delta=0.5)
        step = row("verify, by verify rows: steps", key="wq_b")
        self.near(step["d0"], 142 - 180)
        self.assertEqual(step["change"], "leo_tile_wqb_rope ×2 → mlx_quantized_matmul ×1")
        self.near(row("verify, by verify rows: steps", key="**the block**")["d1"], 100, 2)

        routed = row("Routed experts", block=sixteen)
        self.assertEqual((routed["distinct"], routed["least"], routed["most"], routed["hist"]), (41, 40, 42, "1: 30.0, 3: 11.0"))
        encoded = row("Dispatches encoded", block=sixteen, arm="the block", kernel="**all**")
        self.assertEqual((encoded["n"], encoded["barriers"], encoded["buffers"]), (4, 3, 1))

    def test_static(self):
        tables = self.tables(report.static(self.run_dir))
        (first, second, total, gate) = tables["verify 16 (2-2-2-2-2-2-2-2): ordinary, ratio 2"]
        self.assertEqual((first["needs"], total["needs"]), ("—", "0, 1"))
        self.assertEqual((first["beside"], second["beside"], total["beside"], gate["beside"]), ("1, 3", "0, 3", "3", "0, 1, 2"))
        self.assertAlmostEqual(first["macs"], 16 * 4096 * 1280 / 1e6)
        self.assertAlmostEqual(first["W"], 5.24288)
        self.assertIsNone(total["macs"])
        # The gate has its dispatch in the trace; two tiles share the name of one.
        self.assertEqual((gate["barrier"], gate["unit"], first["barrier"], first["unit"]), ("yes", "SIMD", None, None))

    def test_bytes(self):
        run, block = report.Batch(self.run_dir), ("verify", "16")
        stack = {"stage": "", "part": 0, "layer": 2, "grid": [512, 36, 1], "threadgroup": [256, 1, 1], "inputs": [
            binding("xq", [16], "F32", 64, "op:1"), binding("w1", [384, 1152, 640], "U32", 384_000_000), binding("rw", [96], "F32", 384)]}
        self.assertEqual(report.weights_read(run, block, dict(stack, kernel="leo_moe_grouped_up")), 50_000_000)
        self.assertEqual(report.weights_read(run, block, dict(stack, kernel="leo_moe_grouped_down")), 42_000_000)
        shared = dict(stack, kernel="leo_moe_grouped_shared_up", inputs=[binding("sw1", [1152, 1280], "U32", 1000)])
        self.assertEqual(report.weights_read(run, block, shared), 2000)
        pair = [binding("x", [8, 1024], "F32", 32768, "op:1"), binding("wa", [5120, 256], "U32", 1000), binding("sa", [5120, 32], "U8", 100)]
        for rows, second, read in ((5120, 1, 1100), (640, 640, 2200)):  # wo_b alone binds its weights twice
            names = [dict(b, name=n) for b, n in zip(pair[1:], ("wb", "sb"))]
            tiles = {"kernel": "leo_tile_pair", "layer": 0, "stage": None, "inputs": pair + names, "outputs": [binding("ya", [8 * rows], "BF16", 0), binding("yb", [8 * second], "BF16", 0)]}
            self.assertEqual(report.weights_read(run, block, tiles), read)
            self.assertEqual(report.multiply_adds(tiles), 8 * (rows + second * (second > 1)) * 1024)
        # On the tensor unit: wo_b alone, then wo_a, whose tiles of 16 rows read the weights twice at 20.
        names = [dict(b, name=n) for b, n in zip(pair[1:], ("wb", "sb"))]
        sums = {"kernel": "leo_native_sums", "layer": 0, "stage": None, "n": 20, "grid": [20480, 1, 1], "threadgroup": [128, 1, 1], "inputs": pair + names,
                "outputs": [binding("ya", [20, 5120], "BF16", 0), binding("yb", [1], "BF16", 0)]}
        self.assertEqual((report.weights_read(run, block, sums), report.multiply_adds(sums)), (1100, 20 * 5120 * 1024))
        wo_a = dict(sums, kernel="leo_native_woa", grid=[16384, 2, 1], outputs=[binding("y", [32, 5120], "U8", 0), binding("ys", [32, 160], "U8", 0)],
                    inputs=[pair[0], *(dict(b, name=n) for b, n in zip(pair[1:], "ws"))])
        self.assertEqual((report.weights_read(run, block, wo_a), report.multiply_adds(wo_a)), (2200, 20 * 5120 * 1024))
        # the shared expert: w1 and w3 in one pass, then w2
        up = dict(sums, kernel="leo_native_shared_up", grid=[9216, 1, 1], threadgroup=[256, 1, 1], outputs=[binding("y", [32, 1152], "U8", 0), binding("ys", [32, 36], "U8", 0)],
                  inputs=[pair[0], *(dict(b, name=n, shape=[1152, b["shape"][1]]) for b, n in zip(pair[1:] * 2, ("sw1", "ss1", "sw3", "ss3")))])
        self.assertEqual((report.weights_read(run, block, up), report.multiply_adds(up)), (2200, 2 * 20 * 1152 * 1024))
        down = dict(wo_a, kernel="leo_native_shared_down", grid=[20480, 1, 1], outputs=[binding("sd", [20 * 5120], "F32", 0)])
        self.assertEqual((report.weights_read(run, block, down), report.multiply_adds(down)), (1100, 20 * 5120 * 1024))
        head = dict(sums, kernel="leo_native_head", inputs=[binding("x", [32, 5120], "BF16", 0), dict(pair[1], name="w", shape=[64640, 5120], dtype="BF16")], outputs=[binding("y", [20, 64640], "F32", 0)])
        self.assertEqual(report.multiply_adds(head), 20 * 64640 * 5120)
        passes = [report.weights_read(run, block, dict(head, outputs=[binding("y", [n, 64640], "F32", 0)])) for n in (32, 40)]
        self.assertEqual(passes, [1000, 2000])
        traced = [bool(re.match(report.TRACED["leo_native_head"], f"custom_kernel_leo_native_head{x}")) for x in ("_1_K_5120", "_pack_1_K_5120")]
        self.assertEqual(traced, [True, False])
        self.assertIsNone(report.multiply_adds(dict(head, kernel="leo_native_head_pack")))
        scores = {"kernel": "leo_vmq_scores", "inputs": [binding("w0", [1, 130, 528], "U8", 68640)], "outputs": [binding("S_all", [16 * 32 * 640], "F32", 0)]}
        self.assertEqual(report.multiply_adds(scores), 16 * 32 * 640 * 512)
        gate = {"kernel": "v41_decode_moe_gate", "inputs": [binding("x", [16, 5120], "BF16", 0), binding("w", [384, 5120], "BF16", 0)], "outputs": []}
        self.assertEqual(report.multiply_adds(gate), 16 * 384 * 5120)
        edges = {n: report.edge_bytes(run, ("verify", str(n)), "wq_b+attn sum") for n in (16, 17)}
        self.assertEqual(edges, {16: (16 * 8192 / 1e6, 0), 17: (17 * 8192 / 1e6, 17 * 8192 / 1e6)})

    def test_bytes_of_the_index_chain(self):
        run, block = report.Batch(self.run_dir), ("verify", "16")
        placeholders = [binding(f"gate{i}", [8], "F32", 32) for i in range(1, 8)]
        project = {"kernel": "leo_batch_project", "layer": 2, "stage": None, "grid": [32768, 1, 1], "threadgroup": [128, 1, 1], "inputs": [
            binding("x", [20, 5120], "BF16", 204800, "op:1"), binding("wkv", [512, 5120], "BF16", 5000), binding("wgate", [512, 5120], "BF16", 5000),
            binding("kv0", [1, 1, 512], "F32", 2048), binding("gate0", [1, 1, 512], "F32", 2048), *placeholders],
            "outputs": [binding("kv", [1, 21, 512], "F32", 0), binding("gate", [1, 21, 512], "F32", 0)]}
        self.assertEqual((report.weights_read(run, block, project), report.multiply_adds(project)), (30_000, 2 * 20 * 512 * 5120))
        self.assertEqual({report.kind_of(project, b) for b in project["inputs"][3:]}, {"KV"})
        alone = dict(project, outputs=[binding("kv", [1, 20, 512], "BF16", 0), binding("gate", [1], "BF16", 0)])  # ratio 1: no gate
        self.assertEqual((report.weights_read(run, block, alone), report.multiply_adds(alone)), (15_000, 20 * 512 * 5120))
        slot = binding("slot0", [1, 9000, 68], "U8", 612_000)
        key = {"kernel": "leo_batch_key", "layer": 2, "stage": None, "grid": [1024, 9, 1], "threadgroup": [1024, 1, 1], "inputs": [
            binding("latent", [1, 8, 512], "BF16", 8192, "op:2"), binding("wk", [128, 512], "BF16", 1000), slot], "outputs": [binding("update", [1, 20, 68], "U8", 1360)]}
        self.assertEqual((report.weights_read(run, block, key), report.multiply_adds(key), report.kv_read(key, 612_000)), (8000, 8 * 128 * 512, 12 * 68))
        row = {"kernel": "leo_batch_row", "inputs": [slot], "outputs": [binding("latent", [1, 8, 512], "BF16", 8192), binding("update", [1, 8, 288], "U8", 2304)]}
        self.assertEqual(report.kv_read(row, 612_000), 0)
        gather = {"kernel": "leo_batch_gather", "inputs": [slot], "outputs": [binding("pooled", [16 * 512, 288], "U8", 2_359_296), binding("ci", [16, 512], "I32", 32768)]}
        self.assertEqual((report.kind_of(gather, slot), report.kv_read(gather, 612_000)), ("KV", 2_359_296))
        window = {"kernel": "leo_batch_window", "inputs": [binding("s7", [1, 128, 528], "U8", 67_584), binding("rows", [16, 528], "U8", 8448, "op:1")],
                  "outputs": [binding("block", [1, 1040, 528], "U8", 549_120)]}
        self.assertEqual(([report.kind_of(window, b) for b in window["inputs"]], report.kv_read(window, 540_672)), (["KV", "A"], 1024 * 528))

    def test_a_set_may_have_an_operators_name(self):
        for rank in (0, 1):
            path = self.run_dir / f"rank{rank}/probe-batch-ops.jsonl"
            path.write_text(path.read_text().replace('"arm": "loo-set", "key": "b"', '"arm": "loo-set", "key": "wq_b"'))
        levels = {x["key"]: x for x in self.tables(report.batch(self.run_dir, self.cpu))["verify, by verify rows: levels"]}
        self.near(levels["wq_b"]["0/0"], 180)
        self.near(levels["wq_b (set)"]["0/0"], 200)
    def test_a_gap_in_the_closure_shows(self):
        path = self.run_dir / "rank0/probe-batch-ops.jsonl"
        for rank in (0, 1):
            path = self.run_dir / f"rank{rank}/probe-batch-ops.jsonl"
            path.write_text(path.read_text().replace('"outside": {}', '"outside": {"gate": 40}'))
        self.assertTrue(any("miss {'gate': 40}" in n for n in report.batch(self.run_dir)["notes"]))


class Broken(Batch):
    SHORT = {(24, "twice", "before", 1, 6), (17, "iso-variant", "wq_b/two", 1, 8), (20, "stub-chain", "wq_b", 0, 6), (24, "moe-link", "up", 0, 7), (24, "moe-up", "n16:trim", 1, 6)}
    test_ops = test_static = test_a_set_may_have_an_operators_name = test_gate = None

    def test_refused(self):
        run = report.Batch(self.run_dir)
        block = {n: ("verify", str(n)) for n in BLOCKS}
        self.assertEqual(run.broken, {
            (block[17], "iso-variant", "wq_b/two"): "1 dispatches and 0 copies in round 8 on rank 1, not 2 calls and 1 links",
            (block[20], "stub-chain", "wq_b"): "1 dispatches and 0 copies in round 6 on rank 0, not 2 copies",
            (block[24], "moe-link", "up"): "1 dispatches and 0 copies in round 7 on rank 0, not 1 links",
            (block[24], "moe-up", "n16:trim"): "1 dispatches and 0 copies in round 6 on rank 1, not 2 calls and 1 links"})
        rep = report.batch(self.run_dir, self.cpu)
        tables = self.tables(rep)
        self.assertRegex(self.text, r"\*\*Refused, their chains did not run in full\*\*: .*verify 17 \(3-2-2-2-2-2-2-2\) iso-variant wq_b/two \(1 dispatches")
        price = [x for x in tables["What a dispatch costs"] if x["block"].startswith("verify 24")]
        self.assertEqual([x["refused"] for x in price], ["1 windows are not (4, 4, 1) copies, empty and other dispatches; the first is (0, 0, 1) on rank 1", None])
        self.assertTrue("busy0" not in price[0] and "busy0" in price[1])
        have = lambda title, block, what: any(x["block"].startswith(block) and x["what"].startswith(what) for x in tables[title])
        for n, there in ((16, True), (17, False)):
            self.assertEqual(have("Other kernels at the same rows", f"verify {n}", "alone"), there)
        for n, there in ((17, True), (20, False)):
            self.assertEqual(have("Alone, and the controls", f"verify {n}", "its stubs' copying"), there)


class Spikes(Batch):
    """One late window of a stub on rank 1, three of another on rank 0, and one of each of three references."""
    SPIKES = {(20, "loo", "attn sum", 1, 9): 5000, **{(20, "loo", "wq_b", 0, n): 4000 for n in (6, 10, 14)},
              (17, "full", "", 0, 2): 3000, (17, "repeat", "", 0, 4): 3000, (17, "repeat", "1", 1, 7): 3000}
    test_ops = test_static = test_a_set_may_have_an_operators_name = None

    def test_gate(self):
        """Three pairs with a flagged reference leave five."""
        rep = report.batch(self.run_dir, self.cpu)
        failed = [(x["what"], x["value"], x["block"]) for x in rep["tables"][0]["rows"] if x["ok"] != "yes"]
        self.assertEqual(failed, [("pairs of rounds without a flagged reference", 5, "verify 17 (3-2-2-2-2-2-2-2)")])

    def test_rule(self):
        values = {n: 5000.0 + n % 3 for n in range(12)}
        self.assertEqual(report.spikes({**values, 4: 6000.0}), {})  # not over 1 ms
        self.assertEqual(list(report.spikes({**values, 4: 6100.0})), [4])
        wide = {n: 60_000.0 + 300 * (n % 5 - 2) for n in range(20)}  # MAD 300: the limit is 3558
        self.assertEqual(report.spikes({**wide, 3: 63_400.0}), {})
        self.assertEqual(list(report.spikes({**wide, 3: 56_000.0})), [3])

    def test_pairs(self):
        tables = self.tables(report.batch(self.run_dir, self.cpu, force=True))
        row = lambda title, **want: next(r for r in tables[title] if all(r.get(k) == v for k, v in want.items()))
        flags = [(x["arm"], x["key"], x["rank"], x["round"]) for x in tables["Flagged windows"]]
        self.assertEqual(sorted(flags), [("full", "", 0, 2), ("loo", "attn sum", 1, 9), *(("loo", "wq_b", 0, n) for n in (6, 10, 14)), ("repeat", "", 0, 4), ("repeat", "1", 1, 7)])
        work = "verify 20 (6-2-2-2-2-2-2-2): work in place"
        total = row(work, key="attn sum")
        for r in (0, 1):  # the pair goes on both ranks, though only rank 1 was late
            self.near(total[f"busy{r}"], 40)
            self.assertEqual((total[f"busy{r}"]["kept"], total[f"busy{r}"]["dropped"]), (7, [8]))
        self.near(total["busy1"]["all"], 40 - 5000 / 16)
        self.near(total["busy0"]["all"], 40)
        # Three windows of one arm on a rank: both numbers, no verdict.
        wq_b = row(work, key="wq_b")["busy0"]
        self.near(wq_b, 160)
        self.assertFalse(wq_b["resolved"])
        self.assertIn("(3 windows of an arm flagged) [all pairs: ", self.text)
        # The contrasts of other arms and blocks keep all pairs.
        for title, want in (("TP sums", dict(block="verify 20 (6-2-2-2-2-2-2-2)", what="exchange: real − unit")), ("verify 24 (6-6-2-2-2-2-2-2): work in place", dict(key="attn sum"))):
            self.assertNotIn("all", row(title, **want)["busy1"])
        # A line loses the pairs of all its blocks.
        lines = {(x["key"], x["at"]): x for x in tables["verify, by verify rows: fixed and per row, within a band"]}
        self.near(lines["attn sum", "16, 17, 20, 24"]["b0"], 1, 0.3)
        self.assertEqual(lines["attn sum", "16, 17, 20, 24"]["b0"]["dropped"], [2, 4, 6, 8])
        # A reference is in every contrast of its block: too few pairs are left.
        a = row("Sets, and closure", block="verify 17 (3-2-2-2-2-2-2-2)", what="a")
        for e in (a["busy1"], a["wall0"]):
            self.assertEqual((e["dropped"], e["refused"]), ([2, 4, 6], "5 pairs left"))
        lost = [x for x in tables["Contrasts without their flagged pairs"] if x["table"] == work and x["row"].startswith("attn sum")]
        self.assertEqual([(x["pairs"], x["kept"]) for x in lost], [("8/9", 7)] * 4)


class PlainStep(Batch):
    """Blocks of a plain step: at 8 rows on production's kernels and on two others, and at 3. A layer has 34 dispatches, `a`, `b`, 29 of MLX's own, wo_a twice and hc_post, and
    MLX ends a buffer after 33: the two stubs of the edge keep that end, one stub moves it behind hc_post, the pad brings it back. Only the first round's dispatches are traced."""
    test_ops = test_static = test_a_set_may_have_an_operators_name = test_bytes = test_a_gap_in_the_closure_shows = None
    KERNELS = ["custom_kernel_a_1", "custom_kernel_b_1", "copyuint8", "custom_kernel_leo_tile_woa_2", "custom_kernel_v41_decode_hc_post_b_4", "custom_kernel_probe_copy_1", "custom_kernel_probe_empty_1", "tpc_gather"]
    A, B, CAST, WO_A, POST, STUB, PAD, HEAD = range(1, 9)

    def layer(self, arm):
        edge = {"separate": [self.STUB] * 2, "merge": [self.STUB], "merge-pad": [self.STUB, self.PAD]}.get(arm, [self.A, self.B])
        return edge + [self.CAST] * 29 + [self.WO_A, self.WO_A, self.POST]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir, rng = Path(tmp.name), random.Random(5)
        for rank in (0, 1):
            head, rows, trace, at, ids = dict(event="probe_batch-ops", rank=rank), [], [], 0, iter(range(1, 10**6))
            for cut, n, kernels, whole in (("8", 8, "rule", 12_000), ("8+native", 8, "native", 11_700), ("8+slots", 8, "slots", 12_900), ("3", 3, "rule", 7000)):
                tags = {"pass": "step", "cut": cut, "n": n, "streams": n, "widths": [1] * n, "draft_rows": 0, "depths": [], "kernels": kernels, "completing": 2}
                edge = {"stage": "", "part": 0, "grid": [64, 1, 1], "threadgroup": [64, 1, 1], "groups": [], "native": [], "ignored_outputs": []}
                x, y = binding("x", [n, 8], "BF16", 16 * n, "earlier"), binding("y", [n, 8], "BF16", 16 * n, "op:0")
                shared = [binding("xq", [8], "F32", 32, "op:1"), binding("sw2", [5120, 576], "U32", 1_000_000)]
                stack = [binding("hq", [8], "F32", 32, "op:1"), binding("w2", [384, 5120, 288], "U32", 384_000_000)]
                routed = "v41_decode_moe_down_routed_nb" if kernels == "slots" else "leo_moe_grouped_down"
                for layer in range(40):
                    ops_ = (("a", "a", [x], None), ("b", "b", [y], 4 * layer), ("shared down", "leo_moe_grouped_shared_down", shared, None), ("routed down", routed, stack, None))
                    for i, (op, kernel, inputs, merges) in enumerate(ops_):
                        rows.append(dict(head, kind="census", **tags, **edge, ord=4 * layer + i, layer=layer, role="r", op=op, key=f"{kernel}#0", kernel=kernel, inputs=inputs, outputs=[y],
                                         after=[], merge_from=merges))
                    wrong = kernels == "native" and layer > 37  # the last two layers take one other expert
                    rows.append(dict(head, kind="routes", **tags, layer=layer, rows=n, distinct=40 + wrong, experts_by_rows={"1": 40 + wrong}, up_items=42 + wrong, down_items=41 + wrong,
                                     ids=[0] * (6 * n - 1) + [int(wrong)]))
                arms = [("full", "", whole), *(("repeat", k, whole) for k in ("", "1", "2"))]
                if cut == "8":
                    arms += [("separate", "a+b", 6000), ("merge", "a+b", 5700), ("merge-pad", "a+b", 5950), ("roof", "a", 400), ("roof", "b", 400)]
                for arm, key, us in arms:
                    windows = []
                    for i in range(ROUNDS):
                        at += 40 * MS
                        windows.append([at, at + 30 * MS])
                        busy = round((us + rng.gauss(0, 0.5)) * 1000)
                        first = next(ids)
                        trace.append(dict(name="gpu_command_buffer", start_ns=at, end_ns=at + busy, id=first))
                        t = at
                        def encode(buffer, kernels_, signal, reason=0):
                            nonlocal t
                            for k in kernels_:
                                t += 10
                                trace.append(dict(name="gpu_dispatch", start_ns=t, end_ns=t, id=buffer, kernel=k, grid=[1, 1, 1], tg=[1, 1, 1], aux=0))
                            if signal:
                                trace.append(dict(name="gpu_event_signal", start_ns=t, end_ns=t, id=buffer, aux=9))
                            if reason:
                                trace.append(dict(name="gpu_commit_reason", start_ns=t, end_ns=t, id=buffer, aux=reason))
                        encode(first, [self.CAST] * (40 if arm == "roof" else 1), True)  # a chain runs all its calls in every round
                        for _ in range(40 if i == 0 else 0):
                            mine = self.layer(arm)
                            encode(next(ids), mine[:33], False, 1)
                            encode(next(ids), mine[33:], True)
                        encode(next(ids), [self.HEAD], True)
                    rows.append(dict(head, kind="time", arm=arm, key=key, members=None, layers=sorted([*range(40)] * 2), setting="32:512", occurrences=40, digest_ok=True, bytes=None, copied_bytes=0, **tags,
                                     trace=1, round=list(range(ROUNDS)), window_ns=windows, wall_us=[us + 1000 + rng.gauss(0, 0.5) for _ in range(ROUNDS)]))
            rows.append(dict(head, kind="snapshot", decode="plain", set="short", cases=list("abcdefgh"), pos=[100] * 8, cycle=41))
            rows.append(dict(head, kind="end", completed=ROUNDS, planned=ROUNDS, cycle_blocks=0))
            self.write(rank, "probe-batch-ops.jsonl", rows)
            trace = [dict(name="timeline_start", start_ns=1, end_ns=1), *(dict(name="gpu_op_name", start_ns=1, end_ns=1, id=i, op=k) for i, k in enumerate(self.KERNELS, 1)), *trace,
                     dict(name="timeline_end", start_ns=at + 1, end_ns=at + 1)]
            self.write(rank, "native-timeline.jsonl", [{"name": x["name"], "id": 0, "bytes": 0, "aux": 0, **x} for x in trace])
            (self.run_dir / f"rank{rank}" / "log").write_text("2026-12-23T00:00:00.000001Z  INFO first line\n")
            self.seconds = at / 1e9
        (self.run_dir / "status.json").write_text(json.dumps({"launcher_pid": 60, "ranks": [{"rank": r, "pid": 70 + r} for r in (0, 1)]}))
        self.cpu = [self.top(rank, 2.0) for rank in (0, 1)]

    def test_gate(self):
        """The block of 3 rows has only untouched arms, so its level must hold; without it every block has one to set against, if only the same on other kernels."""
        rep = report.batch(self.run_dir, self.cpu)
        self.assertTrue(rep["accepted"])
        self.assertTrue(any("plain step 41; streams whose compressor completes a row in this step: 2 in step 8, 2 in step 8, native" in n for n in rep["notes"]))
        run = report.Batch(self.run_dir)
        self.assertEqual(report.cpu_limit(run)[0], report.FOREIGN)
        del run.blocks["step", "3"]
        self.assertEqual(report.cpu_limit(run)[0], report.ALTERNATING)

    def test_kernels(self):
        tables = self.tables(report.batch(self.run_dir, self.cpu))
        native, slots = tables["Kernels against each other"]
        for r in (0, 1):
            self.near(native[f"busy{r}"], -300)
            self.near(slots[f"busy{r}"], 900)
        self.assertEqual([(x["key"], x["n"], x["routes"], x["distinct"], x["up_items"]) for x in (native, slots)],
                         [("native", 8, "**differ in 2 of 40 layers, first in 38**", 2, 2), ("slots", 8, "equal", 0, 0)])
        self.assertAlmostEqual(native["share"], -2.5, places=1)
        self.near(tables["step, by step rows: steps"][0]["d0"], 5000)  # 3 to 8 rows on production's kernels alone
        for name, routed in (("step 8", 41.0), ("step 8, slots", 48.0)):  # an expert's 1 MB once per work item, or once per route
            first, *_, whole = tables[f"{name}: weight passes of the MoE by layer"]
            self.assertEqual((first["distinct"], first["routed down MB"], first["shared down"], first["shared down MB"]), (40, routed, 1, 1.0))
            self.assertEqual((whole["distinct"], whole["routed down MB"]), (1600, 40 * routed))

    def test_buffers(self):
        tables = self.tables(report.batch(self.run_dir, self.cpu))
        ends = "after 33, leo_tile_woa_2 #2 (dispatches); after 34, v41_decode_hc_post_b_4 (the evaluation's end)"
        mine = [x for x in tables["Where the command buffers end in the untouched block"] if x["block"] == "step 8"]
        self.assertEqual([(x["layers"], x["n"], x["own"], x["buffers"], x["ends"]) for x in mine if x["type"] == "window only, Engram"], [("1", 34, 29, 2, ends)])
        self.assertEqual([(x["type"], x["n"], x["own"]) for x in mine if x["layers"] == "—"], [("before the layers", 1, 1), ("behind the layers: head and what follows", 1, 0)])
        merge, pad = tables["Boundaries"]
        self.near(merge["busy0"], 300)
        self.near(pad["busy1"], 50)
        self.assertEqual([(x["what"], x["fewer"], x["moved"]) for x in (merge, pad)], [("separate − merge", 40, "**in 40 of 40 layers**"), ("separate − merge-pad", 0, "nowhere")])
        forms = {x["form"]: x for x in tables["Where the command buffers end in the merge arms"]}
        self.assertEqual({k: (x["each"], x["buffers"], x["moved"]) for k, x in forms.items()},
                         {"separate": (34, 2, None), "merge": (33, 1, "**moved in 40 of 40 layers**"), "merge-pad": (34, 2, "nowhere")})
        self.assertEqual(forms["merge-pad"]["ends"], ends)


if __name__ == "__main__":
    unittest.main()
