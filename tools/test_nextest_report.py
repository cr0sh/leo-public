"""Coverage and timeout-only retry policy for the routine check."""
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
import json
from pathlib import Path
import runpy
import tempfile
import unittest
import xml.etree.ElementTree as ET


report = runpy.run_path(str(Path(__file__).with_name("nextest-report.py")))


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Path(tmp.name)
        self.cpu = self.store / "check-cpu"
        self.gpu = self.store / "check"
        self.cpu.mkdir()
        self.gpu.mkdir()
        self.names = [f"fast_{i}" for i in range(16)]
        suites = {"leo-lock::lock": self.names, "new-crate": ["gpu"]}
        listing = {binary: {"testcases": {n: {"filter-match": {"status": "matches"}} for n in names}}
                   for binary, names in suites.items()}
        listing["new-crate"]["testcases"]["ignored"] = {"filter-match": {"status": "mismatch"}}
        (self.gpu / "list.json").write_text(json.dumps({"rust-suites": listing}))
        self.write(self.gpu, "new-crate", ["gpu"])
        self.write(self.cpu, "leo-lock::lock", self.names)

    def gpu_run(self, seconds, waits=(), failure=None, directory=None, line=None):
        """The GPU test took `seconds` of wall clock and waited for the gate in `waits` (seconds after its start)."""
        directory = directory or self.gpu
        self.write(directory, "new-crate", ["gpu"], int(failure is not None), failure)
        tree = ET.parse(directory / "junit.xml")
        case = tree.find("testcase")
        case.set("time", str(seconds))
        tree.write(directory / "junit.xml")
        start = datetime.fromisoformat(case.get("timestamp")).timestamp()
        lines = [json.dumps({"binary": "new-crate", "test": "gpu", "start": start + a, "end": start + b}) for a, b in waits]
        (directory / "metal-gate-waits").write_text("".join(f"{l}\n" for l in [*lines, *([line] if line else [])]))

    def write(self, directory, binary, names, failures=0, reason="test timeout"):
        root = ET.Element("testsuites")
        for i, name in enumerate(names):
            case = ET.SubElement(root, "testcase", classname=binary, name=name,
                                 time="5.005" if i < failures else "1.23",
                                 timestamp="2026-12-22T14:15:50.845+09:00")
            if i < failures:
                ET.SubElement(case, "failure", type=reason)
                ET.SubElement(case, "system-out").text = "\nrunning 1 test\n"
                ET.SubElement(case, "system-err").text = "CLOSE B=2 0.112s\n"
        directory.mkdir(exist_ok=True)
        ET.ElementTree(root).write(directory / "junit.xml")

    def check(self, codes, expected, share="off"):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(report["reconcile"](self.store, codes, {"leo-lock"}, share), expected)
        return output.getvalue()

    def test_clean_partition(self):
        out = self.check([0, 0], 0)
        self.assertIn("17 distinct tests", out)
        self.assertIn("GPU: 1 tests, span 1.230 s, sum 1.230 s", out)
        self.assertEqual(out.count("  pass  "), 15)
        self.assertNotIn("retry", out)

    def reserve(self):
        path = self.gpu / "list.json"
        listing = json.loads(path.read_text())
        listing["rust-suites"]["leo-model"] = {"testcases": {
            name: {"filter-match": {"status": "mismatch" if name == "ignored" else "matches"}}
            for name in ("other", "ignored", "first")}}
        path.write_text(json.dumps(listing))
        peer = self.store / "check-peer/check"
        peer.mkdir(parents=True)
        self.write(peer, "leo-model", ["first", "other"])
        return peer

    def test_only_one_confirmed_effective_throttle(self):
        status = {"event": "quiet_status", "schema": 1, "throttle": "none"}
        text = json.dumps(status)
        throttle = report["throttle"]
        self.assertEqual(throttle(text), "none")
        self.assertEqual(throttle(json.dumps({**status, "throttle": "40"})), "40")
        for bad in ("", "quiet: throttle none", text + "\n" + text, '{"throttle":"40",' + text[1:],
                    json.dumps({**status, "schema": 2}), json.dumps({**status, "event": "quiet"}),
                    json.dumps({**status, "throttle": None}), json.dumps({**status, "throttle": "none?"})):
            with self.subTest(text=bad):
                self.assertEqual(throttle(bad), "unknown")

    def test_peer_holder_stats_share_the_local_report_format(self):
        peer = self.reserve()
        (peer / "gpu-stats").write_text("1 181.51 62987654321\n")
        (self.gpu / "gpu-stats").write_text("2 5.31 99000000000\n")
        out = self.check([0, 0, 0], 0, "peer")
        self.assertIn("GPU peer: 2 tests, span 1.230 s, sum 2.460 s, 1 slots, holder 181.51 s, "
                      "lowest available 62.99 GB", out)
        self.assertIn("GPU: 1 tests, span 1.230 s, sum 1.230 s, 2 slots, holder 5.31 s, "
                      "lowest available 99.00 GB", out)

    def test_split_sorted_exact_lib_only(self):
        self.reserve()
        keys = report["workspace"](self.store)
        self.assertEqual(report["peer_filter"](keys), r"(binary_id(/^leo\-model$/) and test(/^(first|other)$/))")
        keys.update(("leo-model", name) for name in ("a.+", "b/x", "x", "x1", "z|z"))
        keys.add(("leo-model::test", "b/x"))
        self.assertEqual(report["peer_filter"](keys),
                         r"(binary_id(/^leo\-model$/) and test(/^(a\.\+|b\/x|other|x|z\|z)$/))")

    def test_reserved_lane_requires_exact_evidence(self):
        peer = self.reserve()
        for names in (["first"], ["first", "first", "other"], ["first", "other", "ignored"]):
            self.write(peer, "leo-model", names)
            with self.assertRaises(ValueError):
                self.check([0, 0, 0], 0, "peer")
        self.write(peer, "leo-model", ["first", "other"])
        for codes in ([0, 0], [0, 0, 100], [0, 0, 75]):
            with self.assertRaises(ValueError):
                self.check(codes, 0, "peer")
        # Correct total coverage is not enough if the lanes are swapped.
        self.write(self.gpu, "leo-model", ["first", "other"])
        self.write(peer, "new-crate", ["gpu"])
        with self.assertRaises(ValueError):
            self.check([0, 0, 0], 0, "peer")

    def test_peer_clock_and_gate_are_independent(self):
        peer = self.reserve()
        path = peer / "junit.xml"
        tree = ET.parse(path)
        stamp = "2026-12-23T14:15:50.845+09:00"
        for case in tree.iter("testcase"):
            case.set("timestamp", stamp)
        case.set("time", "7.5")
        tree.write(path)
        start = datetime.fromisoformat(stamp).timestamp()
        wait = {"binary": "leo-model", "test": "other", "start": start + 1, "end": start + 4}
        waits = peer / "metal-gate-waits"
        waits.write_text(json.dumps(wait))
        out = self.check([0, 0, 0], 0, "peer")
        self.assertIn("GPU peer: 2 tests, span 7.500 s, sum 5.730 s", out)
        self.assertIn("GPU: 1 tests, span 1.230 s", out)
        waits.write_text(json.dumps({**wait, "binary": "new-crate", "test": "gpu"}))
        with self.assertRaisesRegex(ValueError, "unknown test"):
            self.check([0, 0, 0], 0, "peer")
        waits.write_text("")
        self.check([0, 0, 0], 0, "peer")
        self.assertEqual((self.gpu / "retry-filter").read_text(), r"(binary_id(/^leo\-model$/) and test(/^other$/))")
        self.write(self.store / "check-retry", "leo-model", ["other"])
        self.assertIn("7.500 → 1.230", self.check([0, 0, 0, 0, 0], 0, "peer"))

    def test_global_overload_and_local_retry_keep_a_delivered_failure(self):
        peer = self.reserve()
        self.write(self.cpu, "leo-lock::lock", self.names, 9)
        self.write(self.gpu, "new-crate", ["gpu"], 1)
        self.write(peer, "leo-model", ["first", "other"], 1)
        self.assertIn("11 timeouts", self.check([100, 100, 100], 1, "peer"))
        self.assertFalse(list(self.store.glob("*/retry-filter")))
        self.write(self.cpu, "leo-lock::lock", self.names)
        self.write(peer, "leo-model", ["first", "other"], 1, "test failure")
        self.check([0, 100, 100], 0, "peer")
        self.assertNotIn("model", (self.gpu / "retry-filter").read_text())
        self.write(self.store / "check-retry", "new-crate", ["gpu"])
        self.assertIn("failure  leo-model first", self.check([0, 100, 100, 0, 0], 1, "peer"))

    def test_timeout_retry_recovers_only_its_exact_case(self):
        self.write(self.cpu, "leo-lock::lock", self.names, 1)
        self.check([100, 0], 0)
        self.assertEqual((self.cpu / "retry-filter").read_text(),
                         r"(binary_id(/^leo\-lock::lock$/) and test(/^fast_0$/))")
        self.assertFalse((self.gpu / "retry-filter").exists())
        retry = self.store / "check-cpu-retry"
        self.write(retry, "leo-lock::lock", ["fast_0"])
        out = self.check([100, 0, 0, 0], 0)
        self.assertIn("17 distinct tests", out)
        self.assertIn("5.005 → 1.230 s  pass", out)
        self.write(retry, "leo-lock::lock", ["fast_0"], 1)
        self.assertIn("test timeout", self.check([100, 0, 100, 0], 1))

    def test_panics_and_ambiguous_capture_are_not_timeouts(self):
        examples = [
            ("message", "thread '<unnamed>' (123) panicked at src/lib.rs:5"),
            ("failure", "assertion `left == right` failed"),
            ("system-out", "child rank 1 exited with signal: 6 (SIGABRT)"),
            ("system-err", "thread 'worker' panicked at: mismatch"),
            ("system-err", "rank 1: PANICKED AT src/lib.rs:1"),
            ("system-err", "fatal runtime error: failed to initiate panic"),
            ("system-err", "thread 'x' has overflowed its stack"),
            ("system-err", "stack overflow"),
            ("system-err", "Process aborted"),
            ("system-err", "child died: SIGSEGV"),
            ("system-err", "error: test failed"),
            ("system-err", "GPU memory budget exceeded (3 slots needed)"),
            ("system-out", "memory short"),
            ("system-out", None),
            ("system-err", None),
        ]
        for field, value in examples:
            with self.subTest(field=field, value=value):
                self.write(self.gpu, "new-crate", ["gpu"], 1)
                path = self.gpu / "junit.xml"
                tree = ET.parse(path)
                case = tree.find("testcase")
                if field == "message":
                    case.find("failure").set(field, value)
                elif value is None:
                    case.remove(case.find(field))
                else:
                    case.find(field).text = value
                tree.write(path)
                self.check([0, 100], 1)
                self.assertFalse((self.gpu / "retry-filter").exists())

    def test_assertion_survives_recovered_timeout(self):
        self.write(self.cpu, "leo-lock::lock", self.names, 1, "test failure")
        self.write(self.gpu, "new-crate", ["gpu"], 1)
        self.check([100, 100], 0)
        self.assertFalse((self.cpu / "retry-filter").exists())
        self.write(self.store / "check-retry", "new-crate", ["gpu"])
        self.assertIn("failure  leo-lock::lock fast_0", self.check([100, 100, 0, 0], 1))

    def test_overload_is_across_groups(self):
        self.write(self.cpu, "leo-lock::lock", self.names, 10)
        self.write(self.gpu, "new-crate", ["gpu"], 1)
        self.assertIn("host overloaded: 11 timeouts", self.check([100, 100], 1))
        self.assertFalse(list(self.store.glob("*/retry-filter")))
        # A timeout containing a panic isn't retryable but still counts towards overload.
        path = self.gpu / "junit.xml"
        tree = ET.parse(path)
        tree.find("testcase/failure").set("message", "worker panicked at src/lib.rs:5")
        tree.write(path)
        self.assertIn("host overloaded: 11 timeouts", self.check([100, 100], 1))
        self.assertFalse(list(self.store.glob("*/retry-filter")))

    def test_refuses_missing_duplicate_or_wrong_group(self):
        for names in ([], ["gpu", "gpu"], ["fast_0"]):
            self.write(self.gpu, "new-crate", names)
            with self.assertRaises(ValueError):
                self.check([0, 0], 0)

    def test_memory_short_and_late_cpu_success_are_not_retryable(self):
        self.write(self.gpu, "new-crate", ["gpu"], 1)
        path = self.gpu / "junit.xml"
        tree = ET.parse(path)
        tree.find("testcase/system-err").text = "memory short (another process), not a slow test"
        tree.write(path)
        self.assertIn("not a slow test", self.check([0, 100], 1))
        self.write(self.gpu, "new-crate", ["gpu"])
        self.write(self.cpu, "leo-lock::lock", self.names, 1)
        path = self.cpu / "junit.xml"
        tree = ET.parse(path)
        case = tree.find("testcase")
        case.remove(case.find("failure"))
        tree.write(path)
        self.assertIn("over 5 s", self.check([0, 0], 1))

    def test_gate_waits_are_not_the_tests_own_time(self):
        for seconds, waits, own, waited in [
            (6.5, [(0.5, 3.5)], 3.5, 3),
            (6.5, [(1, 3), (0.5, 2.5), (1, 2), (4, 4.5)], 3.5, 3),  # children waiting at the same time
            (3, [(-2, 0.5), (2.5, 9)], 2, 1),  # clipped to the test
        ]:
            with self.subTest(waits=waits):
                self.gpu_run(seconds, waits)
                out = self.check([0, 0], 0)
                self.assertIn(f"{own:7.3f} s  GPU  pass  new-crate gpu  (+{waited:.3f} s gate wait)", out)
                self.assertIn(f"1 tests, sum {waited:.3f} s, longest {waited:.3f} s  new-crate gpu", out)
                self.assertIn(f"GPU: 1 tests, span {seconds:.3f} s, sum {own:.3f} s", out)
        self.gpu_run(3, [(-2, -1), (4, 5)])
        self.assertNotIn("gate", self.check([0, 0], 0))

    def test_own_time_over_the_ceiling_is_a_timeout(self):
        retry = self.store / "check-retry"
        for seconds, waits, failure, code in [
            (5.1, [], None, 0),
            (8.1, [(0, 3)], None, 0),  # finished, but slow by itself
            (15, [(0, 9.5)], "test timeout", 100),  # killed at the wall limit
            (15, [], "test timeout", 100),
        ]:
            with self.subTest(seconds=seconds, waits=waits):
                self.gpu_run(seconds, waits, failure)
                (self.gpu / "retry-filter").unlink(missing_ok=True)
                self.assertIn("retrying 1 timeout(s) once", self.check([0, code], 0))
                self.assertIn("new\\-crate", (self.gpu / "retry-filter").read_text())
                self.gpu_run(1, directory=retry)
                self.check([0, code, 0, 0], 0)
                self.gpu_run(seconds, waits, failure, retry)
                self.assertIn("test timeout  new-crate gpu", self.check([0, code, 0, code], 1))
        # It counts towards the overload, and a failure after a wait stays one.
        self.write(self.cpu, "leo-lock::lock", self.names, 10)
        self.gpu_run(8.1, [(0, 3)])
        self.assertIn("host overloaded: 11 timeouts", self.check([100, 0], 1))
        self.write(self.cpu, "leo-lock::lock", self.names)
        self.gpu_run(12, [(0, 10)], "test failure")
        self.assertIn("failure  new-crate gpu", self.check([0, 100], 1))
        # A slow pass does not explain nextest's own failure.
        self.gpu_run(8.1)
        with self.assertRaisesRegex(ValueError, "unexpected nextest exit 100"):
            self.check([0, 100], 1)

    def test_refuses_bad_gate_waits(self):
        good = {"binary": "new-crate", "test": "gpu", "start": 2, "end": 3}
        for line in ["x", "1", "{", '{"binary": "new-crate"}', *map(json.dumps, [
            {**good, "test": "other"}, {**good, "binary": "leo-lock::lock"}, {**good, "end": 1},
            {**good, "start": None}, {**good, "end": float("nan")}, {**good, "end": float("inf")},
        ])]:
            with self.subTest(line=line):
                self.gpu_run(1, line=line)
                with self.assertRaisesRegex(ValueError, "metal-gate-waits"):
                    self.check([0, 0], 0)
