#!/usr/bin/env python3
"""The figures behind the prices of deep prefix hits: tools/mem-sample.py's sums, tools/mem-client.py's specs and
tools/mem-report.py's growth. Run: python3 -m unittest discover tools"""
import argparse
import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sample, client, report = load("mem-sample"), load("mem-client"), load("mem-report")
pages = lambda gb: int(gb * 1e9 / sample.PAGE)


class Sample(unittest.TestCase):
    def test_the_sums_are_leo_ranks(self):
        # (free, file cache, inactive file cache, process pages) and the steady figure, as in steady.rs's tests.
        for free, file, inactive, process, want in [
            (7.2, 66.7, 34.17, 2.8, 41.37),
            (12.58, 47.46, 47.46, 17.57, 40.43),
            (9, 34, 34, 24, 25.0),
            (60, 80, 23.9, 20, 0.0),
        ]:
            total, quarter = sample.totals(pages(free), 0, 0, 0, pages(file), pages(process))
            self.assertAlmostEqual(total, free + file, 2)
            self.assertAlmostEqual(sample.steady(free + inactive, quarter, inactive), want, 2)
        # Speculative pages are file-backed too, purgeable and reusable ones process pages: each counts once.
        total, quarter = sample.totals(*map(pages, (30, 5, 2, 3, 40, 25)))
        self.assertAlmostEqual(total, 75, 2)
        self.assertAlmostEqual(quarter, 80, 2)

    def test_fast_lines_come_between_the_full_ones(self):
        out = subprocess.run([sys.executable, str(TOOLS / "mem-sample.py"), "--fast", "4", "--duration", "0.6"], capture_output=True, text=True, check=True).stdout
        lines = [json.loads(x) for x in out.splitlines()]
        full = [x for x in lines if "avail_gb" in x]
        quick = [x for x in lines if "avail_gb" not in x]
        self.assertTrue(full and len(quick) > 3, (len(full), len(quick)))
        self.assertTrue(all(set(x) == {"t_ms", "total_gb", "quarter_gb"} and x["quarter_gb"] >= x["total_gb"] > 0 for x in quick))
        self.assertTrue(all(x["steady_gb"] <= x["avail_gb"] for x in full))


class Client(unittest.TestCase):
    def test_a_suffix_can_come_from_another_place(self):
        src = client.Source.__new__(client.Source)
        src.tok, src.ids = object(), list(range(2_000_000))
        sent = []
        client.post = lambda url, prompt, most, label, extra: sent.append((label, prompt))
        for spec in ("a=1000@1", "b=1000@1:20", "c=1000@1:20@3"):
            client.one(src, spec, argparse.Namespace(url="", max_tokens=1))
        (_, a), (_, b), (_, c) = sent
        self.assertEqual(([x for x, _ in sent], a, b[:1000], c[:1000]), (["a", "b", "c"], a, a, a))
        self.assertEqual((b[1000:], c[1000:]), (list(range(151_000, 151_020)), list(range(450_000, 450_020))))


class Report(unittest.TestCase):
    def test_the_growth_of_a_hit(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            t0 = 1_798_000_000_000
            (d / "client.jsonl").write_text(json.dumps({"phase": "deep", "label": "x", "status": 200, "prompt_tokens": 137_217, "cached_tokens": 129_024, "send_ms": t0 + 1000, "end_ms": t0 + 2000}) + "\n")
            (d / "runs.txt").write_text(f"serve-deep={d}\n")
            for h, dip in (("a", 5.0), ("b", 6.0)):
                lines = []
                for ms in range(0, 2500, 4):
                    low = 1400 <= ms < 1410  # between two full samples
                    # a quarter of 2 GB of process memory goes with it
                    lines.append({"t_ms": t0 + ms + 0.5, "total_gb": 80 - dip * low, "quarter_gb": 84 - (dip + 0.5) * low})
                for ms in range(0, 2500, 250):
                    lines.append({"t_ms": t0 + ms, "avail_gb": 60 - (ms == 1500), "steady_gb": 50, "file_backed_gb": 40, "compressed_gb": 1 + 0.2 * (ms >= 1500)})
                (d / f"mem-{h}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
            for r in (0, 1):
                (d / f"rank{r}").mkdir()
                stamp = lambda ms: report.datetime.fromtimestamp((t0 + ms) / 1000, report.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
                text = f"{stamp(900)}  INFO idle memory sample raw=60000000000 mlx_cache=3000000000 mlx_active=1 prefix_used=0 prefix_budget=0 effective=63000000000\n"
                (d / f"rank{r}/log").write_text(text + (f"{stamp(1001)}  INFO admission memory id=1 cache_limit=4000000000\n" if r == 0 else ""))
            sys.argv = ["mem-report.py", str(d)]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                report.main()
            rows = [x for x in out.getvalue().split("### Growth beyond the cache's refill")[1].splitlines() if x.startswith("| x ")]
            self.assertEqual(rows, [
                "| x | 129024 + 8192 | 0 | 4 | 5.00 | 5.50 | 1.00 | **4.50** | 50.00 | 59.00 | 0.20 | 4.0 |",
                "| x | 129024 + 8192 | 1 | 4 | 6.00 | 6.50 | 1.00 | **5.50** | 50.00 | 59.00 | 0.20 | 4.0 |",
            ])


if __name__ == "__main__":
    unittest.main()
