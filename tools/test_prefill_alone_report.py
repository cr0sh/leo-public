#!/usr/bin/env python3
"""Tests of prefill-alone-report.py on synthetic runs with known answers. No GPU.
Run: python3 -m unittest discover -s tools -p 'test_*.py'"""
import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("prefill_alone_report", HERE / "prefill-alone-report.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

NULL, CLOCK, BLOCKS = 2.0, 30.0, 8


class Report(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path, self.rng, self.rows = Path(tmp.name) / "r.jsonl", random.Random(3), []

    def case(self, part, case, us, tag="control", slow=lambda block, j: False, **meta):
        """us: a number, or one per input set. The first repetition is far too long and must not count; nor must one with
        `slow(block, j)`, whose clock workload before it is slow and which itself takes 1.5 times as long."""
        per = us if isinstance(us, list) else [us]
        samples = []
        for block in range(BLOCKS):
            for round_ in range(2):
                out = []
                for j in range(4):
                    late = slow(block, j)
                    length = per[(2 * block + round_ + j) % len(per)] * (1.5 if late else 1) + self.rng.gauss(0, 0.01) + (500 if j == 0 else 0)
                    out += [CLOCK * (1.5 if late else 1), length]
                samples.append(dict(block=block, round=round_, k=4, us=out + [CLOCK]))
        self.rows.append(dict(kind="case", part=part, case=case, tag=tag, pipelines=["k"], samples=samples, **meta))

    def part(self, part, **more):
        self.case(part, "null", NULL)
        self.rows.append(dict(kind="part", part=part, blocks=BLOCKS, cases=2, seconds=1.0, peak_bytes=1, routes="real", **more))

    def report(self):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        rep = tool.report(self.path)
        json.dumps(tool.base.plain(rep), allow_nan=False)
        return rep, tool.base.markdown(rep)

    def test_transit_contrasts(self):
        for key, us in (("w0r0", 10.0), ("w0r1", 13.0), ("w1r0", 15.0), ("w1r1", 17.0)):
            self.case("transit", f"4096/{key}", us, bytes=4096, names=["x @1"])
        self.part("transit")
        rep, text = self.report()
        row = rep["tables"][0]["rows"][0]
        for k, want in (("write", 5), ("read", 2), ("cold", 3), ("joint", 7)):
            self.assertAlmostEqual(row[k]["mean"], want, delta=0.05)
        self.assertAlmostEqual(row["none"], 10, delta=0.05)
        self.assertAlmostEqual(row["rate"], 8192 / 7 / 1e3, delta=0.05)
        self.assertIn("null 2.0", text)
        self.assertIn("clock workload median 30.0 µs, p5 – p95 30.0 – 30.0; dropped 0 of 192 repetitions", text)

    def test_repetitions_at_another_clock_are_dropped_and_counted(self):
        meta = dict(op="act", rows=1, read_bytes=1000, write_bytes=1000)
        self.case("glue", "steady", 10.0, **meta)
        self.case("glue", "sometimes", 10.0, slow=lambda block, j: j == 2, **meta)
        self.case("glue", "never", 10.0, slow=lambda block, j: True, **meta)
        self.part("glue")
        rep, text = self.report()
        steady, sometimes, never = rep["tables"][0]["rows"]
        self.assertAlmostEqual(sometimes["us"]["mean"], 10, delta=0.05)
        # Repetitions 1 and 2 have the slow workload after and before them; 3 counts.
        self.assertEqual(steady["kept"], 1)
        self.assertAlmostEqual(sometimes["kept"], 1 / 3)
        self.assertEqual((never["us"], never["kept"], never["chunk"]), (None, 0, None))
        self.assertIn("under half kept in", text)

    def test_ladder_steps(self):
        # One dispatch 3 µs; one more 2; waiting 1 more, an encoder 0.5 more, a buffer 4 more; a cut of 100 µs of reading 5.
        each = dict(independent=2, barrier=3, encoder=3.5, buffer=7)
        meta = dict(launch="k@128", grid=[4, 1, 1], group=[2, 1, 1], read_bytes=1000)
        for link, us in each.items():
            for k in (1, 4, 8) if link == "barrier" else (8,):
                self.case("ladder", f"k@128/empty/{link}/{k}", 3 + (k - 1) * us, work="empty", link=link, k=k, **meta)
        for k in (1, 4, 8):
            self.case("ladder", f"k@128/read/barrier/{k}", 100 + (k - 1) * 5, work="read", link="barrier", k=k, **meta)
        self.part("ladder")
        row = self.report()[0]["tables"][0]["rows"][0]
        for what, want in dict(dispatch=2, drain=1, encoder=0.5, buffer=4, pieces=5, pieces4=5, dependent4=3).items():
            self.assertAlmostEqual(row[what]["mean"], want, delta=0.02, msg=what)
        self.assertEqual(row["grid"], "4×1×1")

    def test_expert_fit_and_layers(self):
        for rows, us in ((1000, [90.0, 110.0]), (2000, [140.0, 160.0]), (4000, [240.0, 260.0])):
            self.case("experts", f"down/{rows}", us, tag="probe", op="down", rows=rows,
                      active=[10, 20], tiles64=[20, 40], tiles16=[60, 90], expert_bytes=1000, plan="p", routes="real")
        self.part("experts")
        rep, _ = self.report()
        table, fit = rep["tables"]
        self.assertEqual(table["rows"][0]["per64"], 2.0)
        self.assertAlmostEqual(fit["rows"][0]["a"]["mean"], 50, delta=1)
        self.assertAlmostEqual(fit["rows"][0]["b"]["mean"], 50, delta=0.5)
        self.assertLess(fit["rows"][0]["off"], 0.02)

    def test_multiply_says_whether_the_bytes_agree(self):
        meta = dict(group="wq_b", rows=128, flops=1e6)
        verdict = [dict(differ=3, values=100, rel_l2=1e-4)]
        self.case("multiply", "wq_b/128/mxfp8", 20.0, tag="probe", form="mxfp8", **meta)
        self.case("multiply", "wq_b/128/bf16", 15.0, form="bf16", against_mxfp8=verdict, **meta)
        self.part("multiply")
        rep, text = self.report()
        row = rep["tables"][0]["rows"][0]
        self.assertAlmostEqual(row["saved"]["mean"], 5, delta=0.05)
        self.assertAlmostEqual(row["ratio"], 0.75, delta=0.01)
        self.assertIn("3 of 100 differ", text)

    def test_fastest_roof(self):
        for launch, us in ((256, 20.0), (512, 10.0)):
            self.case("roofs", f"array/read/{launch}", us, what="array", op="read", bytes=1 << 20, threads=1024, group=launch,
                      order="wave", read_bytes=1 << 20, write_bytes=0)
        self.part("roofs")
        row = self.report()[0]["tables"][0]["rows"][0]
        self.assertEqual(row["launch"], "1024 / 512 wave")
        self.assertAlmostEqual(row["rate"] / row["slow"], 2, delta=0.02)

    def test_operators_per_chunk(self):
        self.case("index", "L2 scores/4096/0", 50.0, tag="probe", op="scores", layer=2, rows=4096, context=0, keys=2048,
                  calls=3, read_bytes=1000, write_bytes=None)
        self.part("index")
        row = self.report()[0]["tables"][0]["rows"][0]
        self.assertAlmostEqual(row["chunk"], 150, delta=0.1)

    def test_incomplete_and_repeated_runs_are_refused(self):
        self.case("glue", "a", 1.0)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.report()
        self.case("glue", "a", 1.0)
        self.part("glue")
        with self.assertRaisesRegex(ValueError, "twice"):
            self.report()


if __name__ == "__main__":
    unittest.main()
