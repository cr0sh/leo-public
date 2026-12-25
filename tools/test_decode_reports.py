#!/usr/bin/env python3
"""Tests of the decode profile's report tools on synthetic runs with known answers. No GPU, ranks or real traces.
Run: python3 -m unittest discover -s tools -p 'test_*.py'"""
import contextlib
import importlib.util
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def tool(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ops, cycle = tool("decode-ops-report"), tool("decode-cycle-report")


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.rng = random.Random(7)

    def render(self, rep):
        """Both output forms work on the report; returns the Markdown."""
        json.dumps(ops.plain(rep), allow_nan=False)
        for t in rep["tables"]:
            self.assertTrue(all(r["tag"] in ("direct", "probe", "control", "logical", "inference", "estimate") for r in t["rows"]))
        return ops.markdown(rep)


def arm(name, us, key="", pass_="verify", occurrences=1, layers=(), setting="32:512", **more):
    return dict(arm=name, us=us, key=key, occurrences=occurrences, layers=list(layers), setting=setting, **{"pass": pass_}, **more)


def ops_rows(rank, rng, arms, rounds=20, census=(), cycles=(), noise=2.0):
    """One rank's decode-ops file. A round's shared drift is far larger than the arms' own noise."""
    drift = [rng.gauss(0, 300) for _ in range(rounds)]
    head = dict(event="probe_decode-ops", rank=rank)
    rows = [dict(head, kind="census", **{"pass": "verify"}, **c) for c in census]
    rows.append(dict(head, kind="snapshot", depth=1, rows=2, draft_rows=1, pos=4608, fidelity="matched cycle trace",
                     replay_trace=[[1, 2, 0, 1]]))
    rows += [dict(head, kind="time", arm="cycle", trace=0, **c) for c in cycles]
    for a in arms:
        a = dict(a)
        us = a.pop("us") + rank * 5
        rows.append({**head, "kind": "time", "trace": 0, "bytes": None, "digest_ok": True,
                     "round": list(range(rounds)), "order": list(range(rounds)),
                     "wall_us": [us + d + rng.gauss(0, noise) for d in drift], **a})
    return rows + [dict(head, kind="end", completed=rounds, planned=rounds, cycle_blocks=0, budget_stop=False)]


class DecodeOps(Fixture):
    def run_dir(self, arms, edit=None, **kw):
        run = self.dir / "run"
        for rank in (0, 1):
            rows = ops_rows(rank, self.rng, arms, **kw)
            if edit:
                edit(rank, rows)
            write(run / f"rank{rank}/probe-decode-ops.jsonl", rows)
        return run

    LIMITS = [arm("limits", us, setting, p, setting=setting) for p, us, setting in [
        ("verify", 15000, "32:512"), ("verify", 14600, "64:4096"), ("verify", 15000, "128:4096"),
        ("draft", 2000, "32:512"), ("draft", 2100, "64:4096"), ("draft", 2000, "128:4096")]]

    def test_limits(self):
        cycles = []
        for block in range(6):
            for setting, ms in (("32:512", 18.0), ("64:4096", 17.0)):
                for i in range(4):
                    rows = 2 + (i + block + (ms < 18)) % 2  # the settings see different class mixes
                    # The first cycle after a switch is far off, as is a class only one setting ran.
                    odd = 50 if i == 0 else 0
                    cycles.append(dict(setting=setting, block=block, since_switch=i, depth=1, rows=rows, draft_rows=1,
                                       ms=ms + 10 * (rows - 2) + odd + self.rng.gauss(0, 0.05), round=[block]))
        rep = ops.limits(self.run_dir(self.LIMITS, cycles=cycles))
        text = self.render(rep)
        by = {(r["what"], r["setting"]): r for r in rep["tables"][0]["rows"]}
        for r in (0, 1):
            faster, slower, same = by["verify", "64:4096"][f"d{r}"], by["draft", "64:4096"][f"d{r}"], by["verify", "128:4096"][f"d{r}"]
            self.assertAlmostEqual(faster["mean"], -0.4, delta=0.01)
            self.assertAlmostEqual(slower["mean"], 0.1, delta=0.01)
            self.assertTrue(faster["resolved"] and slower["resolved"] and not same["resolved"])
            self.assertLess(faster["half"], 0.01)  # paired: the 0.3 ms drift between rounds is gone
            live = rep["tables"][1]["rows"][0][f"d{r}"]
            self.assertAlmostEqual(live["mean"], -1.0, delta=0.1)
            self.assertTrue(live["resolved"])
        self.assertIn("unresolved", text)

    def test_refusals(self):
        def ranks(rank, rows):
            if rank:
                next(r for r in rows if r.get("arm") == "limits")["key"] = "64:512"

        def digest(rank, rows):
            next(r for r in rows if r.get("arm") == "limits")["digest_ok"] = False

        def cut(_, rows):
            rows.pop()

        def twice(_, rows):
            rows += rows[:]

        for edit, why in ((ranks, "ranks disagree"), (digest, "byte check"), (cut, "incomplete"), (twice, "several launches")):
            with self.subTest(why), self.assertRaisesRegex(ValueError, why):
                ops.limits(self.run_dir(self.LIMITS, edit))
        with self.assertRaisesRegex(ValueError, "no arm at the reference"):
            ops.limits(self.run_dir([a for a in self.LIMITS if a["setting"] != "32:512"]))

    def test_unmirrored_round_is_left_out(self):
        rep = ops.limits(self.run_dir(self.LIMITS, rounds=9))
        self.assertIn("4 blocks", rep["notes"][1])
        self.assertIn("1 without a mirror", rep["notes"][1])


    CENSUS = [dict(layer=layer, ord=3 * layer + i, key=f"{k}#0", kernel=k, grid=[1, 1, 1], native=n, native_members=m)
              for layer in (0, 1) for i, (k, n, m) in enumerate(
                  [("a", ["native:a#0#x"], ["Slice", "Slice"]), ("b", [], []), ("sum_partial", [], [])])]
    # Each layer: a 100 µs, b 60 µs, a sum of 40 µs exchange and 10 µs local work; 30 µs show only with all of them gone.
    BLOCK = [arm("full", 5000), arm("null", 5000), arm("allstub", 4550, occurrences=6),
             arm("loo", 4800, "a#0", occurrences=2, layers=(0, 1)), arm("loo", 4880, "b#0", occurrences=2, layers=(0, 1)),
             arm("loo", 4900, "sum_partial#0", occurrences=2, layers=(0, 1)),
             arm("sum-unit", 4920, "sum_partial#0", occurrences=2, layers=(0, 1)),
             arm("group-loo", 4986, "native:a#0#x", occurrences=2, layers=(0, 1)),
             arm("separate", 4680, "a#0+b#0", occurrences=2, layers=(0, 1)),  # occurrences: boundaries removed
             arm("merge", 4660, "a#0+b#0", occurrences=2, layers=(0, 1)),
             arm("ins-enc", 5016, "a#0", occurrences=2, layers=(0, 1)), arm("ins-commit", 5050, "a#0", occurrences=2, layers=(0, 1)),
             arm("separate", 4700, "b#0+sum_partial#0", occurrences=2, layers=(0, 1)),
             arm("merge", 4690, "b#0+sum_partial#0", occurrences=2, layers=(0, 1)),
             arm("skeleton", 4820, "a#0", occurrences=2, layers=(0, 1)),
             arm("skeleton-zero", 4806, "a#0", occurrences=2, layers=(0, 1)),
             arm("relaunch-2", 4940, "a#0", occurrences=2, layers=(0, 1)),
             arm("iso-relaunch-2", 260, "a#0", occurrences=2, layers=(0, 1)),
             arm("roof-best", 120, "a#0", occurrences=2, layers=(0, 1), bytes=36_000_000),
             arm("loo-set", 4690, "both", occurrences=4, layers=(0, 1), members=["a#0", "b#0", "native:a#0#x"]),
             arm("loo-set", 4880, "half", occurrences=1, layers=(1,), members=["1:b#0"]),
             arm("fold", 4000, "verify"), arm("fold", 3900, "plain"),
             arm("iso", 300, "a#0", occurrences=2, layers=(0, 1)), arm("hot", 200, "a#0", occurrences=2, layers=(0, 1)),
             arm("roof", 180, "a#0", occurrences=2, layers=(0, 1), bytes=36_000_000),
             arm("full", 2000, pass_="draft"), arm("fingerprint", 640, "read-64MiB")]

    def test_ops(self):
        cycles = [dict(setting="32:512", block=b, since_switch=i, depth=1, rows=2, draft_rows=d, ms=[90, 7.5][i > 0] + 9 * (d - 1),
                       round=[b]) for b in range(4) for i, d in enumerate((1, 1, 5, 1))]
        pad = lambda rank, rows: rows[0]["native_members"].append("Pad") if rank else None  # not a disagreement
        rep = ops.ops(self.run_dir(self.BLOCK, pad, census=json.loads(json.dumps(self.CENSUS)), cycles=cycles))
        text = self.render(rep)
        rows = [r for t in rep["tables"] for r in t["rows"]]

        def each(what, key=None):
            return next(r for r in rows if what in (r.get("what"), r.get("key")) and key in (None, r.get("key")))

        titled = lambda word: next(t for t in rep["tables"] if word in t["title"])["rows"][0]
        for row, us in ((each("a#0"), 100), (each("b#0"), 60), (each("native:a#0#x"), 7), (titled("removed in place"), 10),
                        (each("full − skeleton: reading and multiplying"), 90), (each("skeleton − copy stub: the rest"), 10),
                        (each("skeleton − skeleton-zero: the first K step's reads"), 7), (each("skeleton-zero − copy stub: the launch"), 3),
                        (titled("relaunched in place"), 30), (each("iso − iso-relaunch-2"), 20), (each("iso − roof-best"), 90),
                        (each("verify − plain"), 100), (each("exchange delay (real − unit)"), 40),
                        (each("local work (unit − copy stub)"), 10), (each("iso − hot"), 50),
                        (each("a#0+b#0"), 10)):
            for r in (0, 1):
                self.assertAlmostEqual(row[f"us{r}"]["mean"], us, delta=3)
                self.assertTrue(row[f"us{r}"]["resolved"])
        added = titled("added in place")
        self.assertAlmostEqual(added["ins-enc0"]["mean"], 8, delta=2)
        self.assertAlmostEqual(added["ins-commit1"]["mean"], 25, delta=2)
        closed = each("residual ε = full − allstub − Σ")
        self.assertAlmostEqual(closed["wall1"]["mean"], 0.03, delta=0.003)
        self.assertTrue(closed["wall1"]["resolved"])
        self.assertNotIn("busy0", closed)
        # The two edges cost 10 and 5 µs in each of two layers.
        pooled = titled("removed in place")
        self.assertEqual((pooled["count"], "all 2 edges" in pooled["key"]), (4, True))
        self.assertAlmostEqual(pooled["ms0"]["mean"], 0.03, delta=0.003)
        self.assertEqual(titled("sets replaced together")["tapped"], 2)
        self.assertAlmostEqual(each("both")["ms1"]["mean"], 0.31, delta=0.003)
        self.assertIn("not to be added: both and half", text)
        self.assertFalse(each("null − full: the tap disarmed")["us0"]["resolved"])
        self.assertEqual(each("native:a#0#x")["members"], "Slice ×2")
        self.assertAlmostEqual(next(r for r in rows if r.get("arm") == "roof")["gbs"], 200, delta=150)
        live = next(r for r in rows if "live" in r)
        self.assertEqual((live["live"], live["cycles"]), (7.5, 8))  # the first cycles and the other class are out
        self.assertAlmostEqual(live["rest"], 0.5, delta=0.3)
        self.assertIn("unresolved", text)

    def test_closure_by_gpu_time(self):
        """With everything stubbed the host cannot keep up: 1 ms of GPU work takes 3 ms. Wall time then misses 1.5 ms of the
        savings; GPU-busy time shows the 0.5 ms that only overlap hides."""
        ms = 1_000_000
        layers = (0, 1)
        census = [dict(c, native=[]) for c in self.CENSUS if c["key"] != "sum_partial#0"]
        spans, arms = [], []
        for name, key, n, wall, buffers in (("full", "", 0, 5000, [(0, 3), (2, 5)]), ("allstub", "", 4, 3000, [(0, 0.5), (2.5, 3)]),
                                            ("loo", "a#0", 2, 3000, [(0, 3)]), ("loo", "b#0", 2, 3500, [(0, 3.5)]),
                                            ("skeleton", "all", 2, 4000, [(0, 4)]), ("skeleton", "a#0", 2, 4500, [(0, 4.5)])):
            windows = []
            for _ in range(20):
                at = 10 * ms * (len(spans) + 1)
                windows.append([at, at + 9 * ms])
                spans.append([(at + (0.2 + a) * ms, at + (0.2 + b) * ms) for a, b in buffers])
            for trace in (0, 1):
                arms.append(arm(name, wall, key, occurrences=n, layers=layers if key else (), trace=trace, window_ns=windows))
        run = self.run_dir(arms, census=census)
        rows = [dict(name="timeline_start", start_ns=1, end_ns=1)]
        rows += [dict(name="gpu_command_buffer", start_ns=round(a), end_ns=round(b)) for one in spans for a, b in one]
        rows.append(dict(name="timeline_end", start_ns=10 ** 12, end_ns=10 ** 12))
        for rank in (0, 1):
            write(run / f"rank{rank}/native-timeline.jsonl", [dict(r, id=i, bytes=0, aux=0) for i, r in enumerate(rows)])
        rep = ops.ops(run)
        self.render(rep)
        last = {t["title"]: t["rows"][-1] for t in rep["tables"] if "closure" in t["title"]}
        for r in (0, 1):
            both = last["verify: closure (F)"]
            self.assertAlmostEqual(both[f"wall{r}"]["mean"], -1.5, delta=0.01)
            self.assertAlmostEqual(both[f"busy{r}"]["mean"], 0.5)
            self.assertAlmostEqual(last["verify: closure of the skeletons"][f"busy{r}"]["mean"], 0.5)
        busy = {r["arm"]: r for t in rep["tables"] if "GPU busy" in t["title"] for r in t["rows"]}
        self.assertAlmostEqual(busy["full"]["busy0"], 5)  # the two buffers overlap
        self.assertAlmostEqual(busy["allstub"]["idle1"], 2)
        self.assertAlmostEqual(busy["allstub"]["lead1"], 0.2)
        self.assertFalse(any("by layer" in t["title"] and t["rows"] for t in rep["tables"]))

    def test_layer_times(self):
        rows, spans, at = [], {}, 1000
        for layer in range(43):  # three more ends belong to the draft
            for part, us in (("mix", 200), ("hc_post_b", 100)):
                i = 2 * layer + (part != "mix")
                start = at + (50_000 if layer == 24 and part == "mix" else 0)
                spans[i] = (start, start + us * (2 if layer in (1, 14) else 1) * 1000)
                at = spans[i][1]
                rows.append(dict(id=i, op=f"custom_kernel_{part}"))
        got = ops.layer_times(rows, spans)
        self.assertEqual((len(got), got[0], got[1], got[24]), (40, (300_000, 0), (600_000, 0), (350_000, 50_000)))
        cells = {r["type"]: r["full0"] for r in ops.layer_table("x", [("full", [[got, got], [got]])])["rows"]}
        self.assertEqual((cells["ordinary"], cells["window only, Engram"], cells["first candidate selection"]), ([300, 0], [600, 0], [350, 50]))
        self.assertEqual(cells["**all, summed**"], [12650, 50])
        self.assertIsNone(ops.layer_times([dict(r, id=r["id"] // 4) for r in rows], spans))  # two layers share a buffer
        self.assertIsNone(ops.layer_times(rows[:60], spans))

    def test_ordinary_layers_of_the_folds(self):
        """The verify commits after a layer's hc_post and after its up; plain decode only after the up."""
        spans, dispatches, arms = [], [], []
        for name, key, buffers in (("full", "", [("up", 300), ("hc_post", 100)]), ("fold", "verify", [("up", 200), ("hc_post", 57)]),
                                   ("fold", "plain", [("up", 232)])):
            windows, plain = [], key == "plain"
            for _ in range(12):
                start = at = 10 ** 9 * (len(windows) + 100 * (len(arms) + 1))
                for layer in range(41):
                    for part, us in buffers:
                        if plain:  # a buffer holds the tail of one layer and the front of the next
                            names = ["leo_fkc_hc_post"] * (layer > 0) + ["leo_fold_moe_up"] * (layer < 40)
                        else:
                            names = [] if layer == 40 else ["leo_moe_rows_up"] if part == "up" else ["down", "hc_post_b"]
                        if names:
                            dispatches += [dict(name="gpu_dispatch", start_ns=at, end_ns=at, id=len(spans), kernel=n) for n in names]
                            spans.append((at, at + us * 1000))
                            at += us * 1000
                windows.append([start, at + 1])
            arms += [arm(name, 5000, key, trace=trace, window_ns=windows) for trace in (0, 1)]
        run = self.run_dir(arms, rounds=12)
        kernels = sorted({d["kernel"] for d in dispatches})
        rows = [dict(name="timeline_start", start_ns=1, end_ns=1, id=0)]
        rows += [dict(name="gpu_op_name", start_ns=1, end_ns=1, id=i, op=k) for i, k in enumerate(kernels)]
        rows += [dict(d, kernel=kernels.index(d["kernel"])) for d in dispatches]
        rows += [dict(name="gpu_command_buffer", start_ns=a, end_ns=b, id=i) for i, (a, b) in enumerate(spans)]
        rows.append(dict(name="timeline_end", start_ns=10 ** 13, end_ns=10 ** 13, id=0))
        for rank in (0, 1):
            write(run / f"rank{rank}/native-timeline.jsonl", [{**r, "bytes": 0, "aux": 0} for r in rows])
        rep = ops.ops(run)
        self.render(rep)
        got = {(r["arm"], r["key"]): r for t in rep["tables"] if t["title"].startswith("Ordinary") for r in t["rows"]}
        plain, verify = got["fold", "plain"], got["fold", "verify"]
        self.assertEqual((verify["own end0"], verify["MoE up1"], plain["MoE up0"]), ([257, 0], [257, 0], [232, 0]))
        self.assertNotIn("own end0", plain)  # its layers do not end a buffer
        self.assertAlmostEqual(plain["d1"]["mean"], -25)
        self.assertNotIn("d0", verify)
        self.assertEqual(got["full", ""]["own end0"], [400, 0])
        folds = next(t for t in rep["tables"] if t["title"].startswith("The folds"))["rows"]
        self.assertEqual({r["type"]: r["plain0"] for r in folds}["ordinary"], [232, 0])

    def test_closure_needs_every_dispatch(self):
        rep = ops.ops(self.run_dir([a for a in self.BLOCK if a["key"] != "b#0"], census=self.CENSUS))
        self.assertIn("covers 4 of 6 dispatches", self.render(rep))

    def experiment(self, rounds=12, shared=False, touch=("custom_kernel_leo_probe_touch_2_128",), own=True):
        """An ordinary layer of 400 µs; the arms change its first buffer. A touch is a buffer of its own that runs beside the layer
        it was submitted in, from 10 to 60 µs after its start."""
        key, spot = "v41_decode_wqb_rope_nb_m8g32#0", "wq_b@ahead"
        spans, dispatches, arms = [], [], []

        def buffer(kernels, start, end, encoded=None):
            at = encoded or start
            dispatches.extend(dict(name="gpu_dispatch", start_ns=at, end_ns=at, id=len(spans), kernel=k) for k in kernels)
            spans.append((start, end))

        inside = "wo_a@in:x#0+0"
        for name, what, first, n in (("full", "", 300, 0), ("touch-next", inside, 298, 40), ("repeat", "", 300, 0), ("touch-next", spot, 292, 39), ("touch-other", spot, 303, 39),
                                     ("touch-none", spot, 301, 39), ("lean", "both", 295, 160), ("relaunch-32x1024-4x4", key, 310, 40),
                                     ("iso", key, 4400, 40), ("stub-chain", key, 400, 40), ("iso-relaunch-32x1024-4x4", key, 4800, 40)):
            if what == spot and not own:
                continue
            windows = []
            for i in range(rounds):
                start = at = 10 ** 9 * (len(windows) + 100 * (len(arms) + 1))
                if name in ops.CHAINS:
                    buffer(["chain"], at, at := at + first * 1000)
                else:
                    for layer in range(40):
                        if name.startswith("touch") and what == spot and layer < 39:
                            alone = layer + 1 in (3, 5) and touch[0].startswith("custom")
                            buffer(touch, at - 50_000 if alone else at + 10_000, at if alone else at + 60_000, at)
                        up = (at, at + (first + i % 3) * 1000)
                        if not shared:
                            buffer(["custom_kernel_leo_probe_touch_2_128"] * (what == inside) + ["leo_moe_rows_up"], *up)
                            buffer(["down", "v41_decode_hc_post_b"], up[1], up[1] + 100_000)
                        else:
                            buffer(["v41_decode_hc_post_b", "leo_moe_rows_up"], up[0], up[1] + 100_000)
                        at = up[1] + 100_000
                windows.append([start, at + 1])
            wall = (first + 100) * 40 if name not in ops.CHAINS else first
            arms += [arm(name, wall, what, occurrences=n, trace=trace, window_ns=windows) for trace in (0, 1)]
        run = self.run_dir(arms, rounds=rounds)
        kernels = sorted({d["kernel"] for d in dispatches})
        rows = [dict(name="timeline_start", start_ns=1, end_ns=1, id=0)]
        rows += [dict(name="gpu_op_name", start_ns=1, end_ns=1, id=i, op=k) for i, k in enumerate(kernels)]
        rows += [dict(d, kernel=kernels.index(d["kernel"])) for d in dispatches]
        rows += [dict(name="gpu_command_buffer", start_ns=a, end_ns=b, id=i) for i, (a, b) in enumerate(spans)]
        rows.append(dict(name="timeline_end", start_ns=10 ** 13, end_ns=10 ** 13, id=0))
        for rank in (0, 1):
            write(run / f"rank{rank}/native-timeline.jsonl", [{**r, "bytes": 0, "aux": 0} for r in rows])
        return run

    def test_experiments(self):
        rep = ops.ops(self.experiment())
        text = self.render(rep)
        tables = {t["title"]: t["rows"] for t in rep["tables"]}
        rows = tables["Experiments: one ordinary layer, GPU busy and wall time"]
        got = {r["what"]: r for r in rows if "@in:" not in r["key"]}
        self.assertAlmostEqual(next(r for r in rows if "@in:" in r["key"])["layer0"]["mean"], -2)
        beside = tables["Touches beside the block"][0]
        # A touch runs from 10 to 60 µs after its layer's first buffer began; for layers 3 and 5 it ends as that begins.
        self.assertEqual((beside["arm"], beside["alone0"], beside["alone1"]), ("touch-next", [3, 5], [3, 5]))
        self.assertAlmostEqual(beside["all0"]["mean"], -8)
        self.assertAlmostEqual(beside["some0"]["mean"], -8)
        self.assertAlmostEqual(got["touch-next − touch-none: the reads"]["layer1"]["mean"], -9)
        for what, us in (("repeat − full: A/A", 0), ("touch-next − full", -8), ("touch-other − full", 3), ("touch-none − full", 1),
                         ("touch-next − touch-other: the lines", -11), ("lean − full", -5), ("relaunch-32x1024-4x4 − full", 10)):
            for r in (0, 1):
                self.assertAlmostEqual(got[what][f"layer{r}"]["mean"], us)
                self.assertAlmostEqual(got[what][f"busy{r}"]["mean"], us * 0.04)
                self.assertAlmostEqual(got[what][f"wall{r}"]["mean"], us * 0.04, delta=0.003)
        self.assertIn("takes 401.0 / 401.0 µs", text)

    def test_no_touch_in_a_buffer_of_its_own(self):
        titles = [t["title"] for t in ops.ops(self.experiment(own=False))["tables"]]
        self.assertIn("Experiments: one ordinary layer, GPU busy and wall time", titles)
        self.assertNotIn("Touches beside the block", titles)

    def test_experiments_need_the_layers(self):
        with self.assertRaisesRegex(ValueError, "does not end a buffer"):
            ops.ops(self.experiment(shared=True))
        with self.assertRaisesRegex(ValueError, "command buffer of its own"):
            ops.ops(self.experiment(touch=("up", "leo_probe_touch_2")))


class Ceilings(Fixture):
    def test_known_rates(self):
        def timing(us):
            return dict(calls=[1, 2, 4], eval_us=[200 + us * n for n in (1, 2, 4)], us_per_call=us, middle_residual_us=0.0)

        for rank in (0, 1):
            rows = [dict(rank=rank, case="fingerprint", block=0, round=0, logical_bytes=64 << 20, eval_us=100.0)]
            for i in range(14):
                noise = 1 if i % 2 else -1
                for own, grid, us in ((True, [49152, 1, 1], 200.0), (False, [262144, 1, 1], 100.0), (False, [524288, 1, 1], 0.5)):
                    # The last launch looks fastest, but its time is lost in the noise.
                    rows.append(dict(rank=rank, case="read", **{"class": "gate"}, threads=256, grid=grid, path_geometry=own, layer=i % 4,
                                     logical_bytes=50_000_000, rotating=timing(us + noise), repeated=timing(us / 2 + noise), round=i))
                rows.append(dict(rank=rank, case="read", **{"class": "head"}, threads=64, grid=[64, 1, 1], path_geometry=True, layer=0,
                                 logical_bytes=50_000_000, rotating=None, repeated=timing(50.0), round=i))
                rows.append(dict(rank=rank, case="ladder", logical_bytes=1 << 28, read=timing(100.0), round=i))
                rows += [dict(rank=rank, case="chase", bytes=1 << 30, hops=h, eval_us=30 + 0.2 * h, round=i) for h in (0, 1024, 4096)]
                for r, name, us in ((1, "gemv_bfloat16_bm4_x", 100.0), (2, "custom_kernel_leo_probe_simd_bfloat16_t", 3 + 5 * noise)):
                    rows.append(dict(rank=rank, case="multiply", kind="mlx-bf16", pipeline=[name], r=r, k=5120, n=1152,
                                     logical_flops=11_796_480 * r, timing=timing(us), round=i))
            write(self.dir / f"run/rank{rank}/probe-ceilings.jsonl", rows)
        rep = ops.ceilings(self.dir / "run", full=True)
        text = self.render(rep)
        reads, every, ladder, multiply, chase, _ = (t["rows"] for t in rep["tables"])
        self.assertEqual([(r["class"], r["role"], r["launch"]) for r in reads],
                         [("gate", "own", "49152×1×1 / 256"), ("gate", "best", "262144×1×1 / 256"), ("head", "own and best", "64×1×1 / 64")])
        self.assertAlmostEqual(reads[0]["rotating0"]["value"], 250, delta=2)
        self.assertAlmostEqual(reads[1]["repeated1"]["value"], 1000, delta=20)
        self.assertFalse(every[2]["rotating0"]["clear"])
        self.assertAlmostEqual(ladder[0]["read0"]["value"], 2684, delta=1)
        self.assertAlmostEqual(multiply[0]["R1"][1]["value"], 117.96, places=2)
        self.assertAlmostEqual(chase[0]["all1"][0], 200)
        self.assertIn("| 118 / 118 | > 2949 / > 2949 | gemv (1); leo_simd (2) |", text)
        self.assertIn("1 GiB", text)


class Boundary(Fixture):
    def ladder(self, reps=20):
        shape = dict(name="gate", grid=[49152, 1, 1], tg=[256, 1, 1], output_bytes=3072)
        rows = [dict(kind="fingerprint", case="empty-dep", shape=dict(shape, name="single"), k=32, bytes=0,
                     wall_us=[90.0] * reps, digest_ok=True)]
        slope = {"empty-indep": 0.5, "empty-dep": 1.25, "split-encoder": 3.0, "split-buffer": 9.0, "work-dep": 2.0,
                 "work-split-encoder": 4.0, "work-split-buffer": 2.0}
        for k in (1, 2, 4, 8, 16, 32, 64):
            for case, s in slope.items():
                rows.append(dict(kind="boundary", case=case, shape=shape, k=k, bytes=0 if "work" not in case else 4096, rank=0,
                                 wall_us=[70 + s * k + self.rng.gauss(0, 0.2) for _ in range(reps)], digest_ok=True))
        return rows

    def test_known_slopes(self):
        write(self.dir / "b.jsonl", self.ladder())
        rep = ops.boundary(self.dir / "b.jsonl", full=True)
        text = self.render(rep)
        brief, rows, _ = (t["rows"] for t in rep["tables"])
        for k, want in (("dispatch", 0.5), ("barrier", 0.75), ("encoder", 1.75), ("buffer", 7.75), ("payload", 2.0)):
            self.assertAlmostEqual(brief[0][k]["mean"], want, delta=0.01)
        got = {r["what"]: r for r in rows}
        for what, want in (("dispatch, no barrier", 0.5), ("barrier", 0.75), ("encoder split instead of the barrier", 1.75),
                           ("buffer split instead of the barrier", 7.75), ("one more dependent dispatch, payload fixed", 2.0)):
            self.assertAlmostEqual(got[what]["us"]["mean"], want, delta=0.01)
            self.assertTrue(got[what]["us"]["resolved"])
        self.assertAlmostEqual(got["dispatch behind a barrier"]["intercept"], 70, delta=0.3)
        self.assertFalse(got["buffer split instead of the barrier, payload fixed"]["us"]["resolved"])
        self.assertIn("Fingerprint", text)

    def test_appended_run_is_refused(self):
        write(self.dir / "b.jsonl", self.ladder() * 2)
        with self.assertRaisesRegex(ValueError, "twice"):
            ops.boundary(self.dir / "b.jsonl")


class Retention(Fixture):
    def rows(self, rounds=20):
        """wq_b reads in 25 µs, the three in 80 with two links of 2 µs; a first read saves half of it, none after 100 MB."""
        wall = lambda us: [us + self.rng.gauss(0, 0.5) for _ in range(rounds)]
        rows = []
        for first in ("read", "touch-128"):
            for target, cold, size in (("wq_b", 25, 21_600_000), ("all", 80, 60_500_000)):
                for mb in (0, 60, 100):
                    for reuse in (False, True):
                        us = 100 + 5 * (2 * cold + mb - (cold / 2 if reuse and mb < 100 else 0))
                        rows.append(dict(case="pair", first=first, target=target, filler_mb=mb, reuse=reuse, calls=5, bytes=size, wall_us=wall(us)))
        for what, us, size in (("wq_b", 27, 21_600_000), ("all", 84, 60_500_000), ("link", 2, 0), ("touch-64x256-128", 60.5, 60_500_000)):
            rows += [dict(case="chain", what=what, calls=n, bytes=size, wall_us=wall(100 + n * us)) for n in (5, 15)]
        rows.append(dict(case="end", rounds=rounds))
        return [dict(r, event="probe_retention", rank=0) for r in rows]

    def test_known_savings(self):
        write(self.dir / "r.jsonl", self.rows())
        rep = ops.retention(self.dir / "r.jsonl")
        self.assertIn("the cold read", self.render(rep))
        short, long, alone = (t["rows"] for t in rep["tables"])
        for rows, cold in ((short, 25), (long, 80)):
            for row in rows:
                for first in ("read", "touch-128"):
                    want = cold / 2 if row["mb"] < 100 else 0
                    self.assertAlmostEqual(row[first]["mean"], want, delta=0.2)
                    self.assertEqual(row[first]["resolved"], want > 0)
                    self.assertAlmostEqual(row[f"{first} share"], want / cold, delta=0.01)
        got = {r["what"]: r for r in alone}
        self.assertAlmostEqual(got["touch-64x256-128"]["gbs"], 1000, delta=5)

    def test_an_incomplete_run(self):
        write(self.dir / "r.jsonl", self.rows()[:-1])
        with self.assertRaisesRegex(ValueError, "one complete"):
            ops.retention(self.dir / "r.jsonl")


class Lagged(Fixture):
    ARMS = {"one": 200, "two-same": 270, "two-serial": 400, "two-other": 330, "merged": 300, "repeat": 300, "merged-sums": 310}

    def run_dir(self, rounds=36, **us):
        """Chain 1 starts each layer 30 µs after chain 0 and ends it 30 µs later; serial ones take turns."""
        spans, dispatches, rows = [], [], [dict(kind="setup", pos=275, planned=rounds)]

        def buffer(op, start, end):
            dispatches.append(dict(name="gpu_dispatch", start_ns=start, end_ns=start, id=len(spans), kernel=op))
            spans.append((start, end))

        for name in self.ARMS:
            rows.append(dict(kind="arm", arm=name, experts=9.5))
        for k, (name, per) in enumerate({**self.ARMS, **us}.items()):
            windows = {0: [], 1: []}
            for n in range(rounds):
                at = begin = 10 ** 9 * (1 + n * 10 + k)
                trace = int(rounds // 3 <= n < 2 * rounds // 3)
                for layer in range(40 * trace):
                    d = per * 1000
                    if not name.startswith("two"):
                        fused = name == "one"
                        buffer(["tpc_two_bfloat16", "leo_fkp_down"][fused], at, at + d // 2)
                        buffer(["custom_kernel_v41_decode_hc_post_b", "leo_fkc_hc_post_4"][fused], at + d // 2, at + d)
                    elif name == "two-serial":
                        for c in (0, 1):
                            buffer("leo_fkc_hc_post_4", at + c * d // 2, at + (c + 1) * d // 2)
                    else:
                        for c in (0, 1):
                            buffer("leo_fkc_hc_post_4", at + c * 30_000, at + d + (c - 1) * 30_000)
                    at += d
                windows[trace].append((n, [begin, max(at, begin + 1) + 1000]))
            for trace, w in windows.items():
                rows.append(dict(kind="time", arm=name, trace=trace, round=[x for x, _ in w], window_ns=[x for _, x in w], wall_us=[per * 40.0] * len(w)))
        rows.append(dict(kind="end", completed=rounds))
        run = self.dir / "lagged"
        write(run / "rank1/probe-lagged.jsonl", rows)
        ops_ = sorted({d["kernel"] for d in dispatches})
        native = [dict(name="timeline_start", start_ns=1, end_ns=1, id=0)] + [dict(name="gpu_op_name", start_ns=1, end_ns=1, id=i, op=k) for i, k in enumerate(ops_)]
        native += [dict(d, kernel=ops_.index(d["kernel"])) for d in dispatches]
        native += [dict(name="gpu_command_buffer", start_ns=a, end_ns=b, id=i) for i, (a, b) in enumerate(spans)]
        native.append(dict(name="timeline_end", start_ns=10 ** 13, end_ns=10 ** 13, id=0))
        write(run / "rank1/native-timeline.jsonl", [{**r, "bytes": 0, "aux": 0} for r in native])
        return run

    def test_known_chains(self):
        rep = ops.lagged(self.run_dir())
        text = self.render(rep)
        got, lag = ({r["arm"]: r for r in t["rows"]} for t in rep["tables"])
        for arm, us in self.ARMS.items():
            self.assertAlmostEqual(got[arm]["layer"], us)
            self.assertAlmostEqual(got[arm]["busy"], us * 0.04)
            if arm != "merged":
                self.assertAlmostEqual(got[arm]["layer/merged"][0], us / 300)
        self.assertAlmostEqual(got["two-same"]["layer/merged-sums"][0], 270 / 310)
        self.assertIn("two-same takes 270.0 µs per ordinary layer for both chains: 0.900 ± 0.000 of merged, 0.871 ± 0.000 of merged-sums.", text)
        self.assertEqual((got["one"]["sums"], got["merged-sums"]["sums"]), ("40 + 40 fused, 0 separate", "0 + 0 fused, 40 separate"))
        self.assertEqual((lag["two-same"]["start"][0], lag["two-same"]["end"][0]), (30, 30))
        self.assertAlmostEqual(lag["two-same"]["share"], 210 / 240, delta=0.001)
        self.assertEqual((lag["two-serial"]["start"][0], lag["two-serial"]["share"]), (200, 0))


class Cycle(Fixture):
    MS = 1_000_000

    def served(self, commit=1.0, classes=((1, 2, 1), (1, 2, 1)), log=None):
        """One request of an activation and five 10 ms cycles. In each: the previous draft runs to 1.5 ms, the layers' buffer
        from 2 to 5, the head's from 5 to 7 but spinning on the gather until 6, this draft from 6.9 on."""
        run = self.dir / "served"
        for rank, cls in enumerate(classes):
            rows, serve, n, clock = [], [], 0, rank * 123_456

            def add(name, a, b=None, id=0, bytes=0, aux=0, **more):
                at = lambda ms: round((s + ms) * self.MS) + 1_000_000_000 - clock
                rows.append(dict(name=name, start_ns=at(a), end_ns=at(a if b is None else b), id=id, bytes=bytes, aux=aux, **more))
                return rows[-1]

            s = 0
            for i, name in enumerate(("serve_spec_model_verify", "serve_spec_model_read", "wob_nb", "tpc_two"), 1):
                add("gpu_op_name", 0, id=i, op=name)
            for k in range(6):
                s = 10 * k
                for name, end in (("serve_apply_decode", 8.1), ("serve_spec_cycle", 8)):
                    serve.append(dict(add(name, 0, end, k, 1), request_id=7))
                    rows.pop()
                add("host_phase", 0, 2, aux=1)
                add("host_phase", 2, 7.5, aux=2)
                add("gpu_dispatch", 0.5, id=n + 1, bytes=1, aux=1, kernel=3, grid=[8, 1, 1], tg=[8, 1, 1])
                late = 0.004 * rank  # rank 1's frames are ready 4 µs later
                for link in (0, 1 << 32):
                    seq = link + k + 1
                    add("tpc_encode", 0.6, id=seq, aux=1)
                    add("tpc_doorbell", 3 + late, id=seq)
                    add("tpc_post", 3 + late, id=seq)
                    add("tpc_send_cqe", 3.02, id=seq)
                    add("tpc_recv_cqe", 3 + 0.004 * (1 - rank) + 0.003, id=seq)
                add("gpu_dispatch", 0.7, id=n + 1, bytes=1, aux=1, kernel=4, grid=[8, 1, 1], tg=[8, 1, 1])
                for part, (at, a, b) in enumerate(((commit, 2, 5), (commit + 0.05, 5, 7), (commit + 0.08, 6.9, 11.5))):
                    n += 1
                    if part:
                        add("gpu_fence_wait", at - 0.02, id=n, bytes=1, aux=100 + n)
                        add("cpu_fence_set", 6 if part == 1 else 6.8, id=100 + n, bytes=1)
                    add("gpu_event_signal", at - 0.01, id=n)
                    add("gpu_encoder_end", at - 0.01, id=n)
                    add("gpu_commit", at - 0.005, at, id=n, aux=5)
                    add("gpu_command_buffer", a, b, id=n, aux=4)
                    add("gpu_compute_pass", a, b, id=n, bytes=1, aux=4)
                add("jaccl_all_gather", 5.5, 6, id=k)
            base = self.dir / f"served/rank{rank}"
            write(base / "native-timeline.jsonl", rows)
            write(base / "serve-timeline.jsonl", serve)
            trace = [[cls[0], cls[1], 1, 8.0, 2, 1, 0, cls[2]]] * (log or 5)
            (base / "log").write_text(json.dumps(dict(event="dspark_request", rank=rank, id=7, trace=trace), separators=(",", ":")) + "\n")
        return run

    def period(self, rep):
        self.render(rep)
        return {r["what"]: round(r["r0"], 6) for r in rep["tables"][0]["rows"]}

    def test_partition_of_a_served_run(self):
        rep = cycle.report(self.served())
        chain = cycle.CHAIN
        self.assertEqual(self.period(rep), {chain["carried"]: 1.5, chain["verify"]: 3, chain["head"]: 1, chain["draft"]: 3,
                                            cycle.SPIN: 1, cycle.QUEUED: 0.5, "**period**": 10})
        overlap = {r["what"]: round(r["r1"], 6) for r in rep["tables"][1]["rows"]}
        self.assertEqual((overlap[cycle.OTHER], overlap["JACCL gather"]), (0.1, 0.5))
        counts = {r["what"]: r["r0"] for r in rep["tables"][2]["rows"]}
        self.assertEqual((counts["command buffers committed"], counts["dispatches"], counts["TP sums"]), (3, 2, 1))
        total = next(t for t in rep["tables"] if "TP sums" in t["title"])["rows"][0]
        self.assertEqual((total["producer"], total["n"]), ("wob_nb", 3))
        self.assertAlmostEqual(total["wait0"], 7, places=2)
        self.assertAlmostEqual(total["wait1"], -1, places=2)  # rank 0's message was there before rank 1 was ready
        self.assertAlmostEqual(total["skew"], 4, delta=total["sure"])
        self.assertIn("2 cycles left out", rep["notes"][0])

    def test_starved_gpu(self):
        """The layers are committed only when the GPU has been out of work for 0.4 ms."""
        got = self.period(cycle.report(self.served(commit=1.9)))
        self.assertEqual((got["GPU idle: host, verify"], got[cycle.QUEUED]), (0.4, 0.1))
        self.assertEqual(sum(got.values()), 20)

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "ranks ran different cycles"):
            cycle.report(self.served(classes=((1, 2, 1), (1, 3, 1))))
        with self.assertRaisesRegex(ValueError, "5 cycles traced, 4 in the log"):
            cycle.report(self.served(log=4))

    def test_self_test(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            cycle.self_test()
        self.assertIn("self-test ok", out.getvalue())


class Statistics(unittest.TestCase):
    def test_simultaneous_coverage(self):
        """Over 12 null series the joint interval misses zero about 5 % of the time, not 12 times that."""
        rng, missed = random.Random(3), 0
        for i in range(100):
            series = {k: {u: rng.gauss(0, 1) for u in range(15)} for k in range(12)}
            missed += any(e["resolved"] for e in ops.intervals(series, draws=200, seed=i).values())
        self.assertLessEqual(missed, 13)

    def test_too_few_blocks(self):
        self.assertFalse(ops.intervals({"a": {0: 1.0, 1: 1.1}})["a"]["resolved"])
        self.assertFalse(ops.intervals({"a": {0: 1.0}})["a"]["resolved"])


class SelfTests(unittest.TestCase):
    def test_decode_profile(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            tool("decode-profile").self_test()
        self.assertIn("self-test ok", out.getvalue())


if __name__ == "__main__":
    unittest.main()
