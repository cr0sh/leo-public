#!/usr/bin/env python3
"""Tests of tools/prefill-overlap-report.py: its synthetic cases (a fully hidden sum, a peer-late sum with and
without a large clock offset, a queued sum, an idle gap that is not signal latency, the no-double-count guard, the
pipeline's pair classes). No traces, ranks or GPU. Run: python3 -m unittest discover -s tools -p 'test_*.py'"""
import contextlib
import importlib.util
import io
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("prefill_overlap_report",
                                              os.path.join(HERE, "prefill-overlap-report.py"))
rep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rep)


class SelfTest(unittest.TestCase):
    def test_synthetic_cases(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rep.self_test()
        self.assertIn("self-test ok", out.getvalue())


if __name__ == "__main__":
    unittest.main()
