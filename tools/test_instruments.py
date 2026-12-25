#!/usr/bin/env python3
"""Tests of tools/instruments.py without Xcode or ranks: fixtures in tools/fixtures/instruments/ and a fake xcrun and
xctrace (fixtures/instruments/bin) on PATH. Run: python3 -m unittest discover -s tools -p 'test_*.py'"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import instruments as ins  # noqa: E402

FX = os.path.join(HERE, "fixtures", "instruments")
FAKE_BIN = os.path.join(FX, "bin")


def fixture(name: str) -> str:
    with open(os.path.join(FX, name)) as f:
        return f.read()


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie child of this process still answers kill 0: ask ps
    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(st) and not st.startswith("Z")


class Parsing(unittest.TestCase):
    def test_list_templates(self):
        g = ins.parse_list(fixture("list-templates.txt"))
        self.assertEqual(sorted(g), ["custom", "standard"])
        self.assertIn("Time Profiler", g["standard"])
        self.assertIn("Metal System Trace", g["standard"])
        self.assertIn("CPU Profiler", g["standard"])
        self.assertNotIn("GPU Counters", g["standard"])
        self.assertEqual(g["custom"], ["Leo Metal Counters"])
        self.assertEqual(len(g["standard"]), 26)

    def test_list_instruments(self):
        g = ins.parse_list(fixture("list-instruments.txt"))
        self.assertIn("Metal GPU Counters", g["standard"])
        self.assertIn("os_signpost", g["standard"])

    def test_toc(self):
        toc = ins.parse_toc(fixture("toc.xml"))
        (r,) = toc["runs"]
        self.assertEqual(r["number"], 1)
        self.assertEqual(r["template"], "Metal System Trace")
        self.assertEqual(r["process"], {"name": "leo-rank", "pid": "4242", "type": "attached"})
        self.assertEqual(r["end_reason"], "Time limit reached")
        self.assertAlmostEqual(r["duration_s"], 2.604073)
        self.assertEqual(r["schemas"].count("tick"), 1)
        self.assertEqual(r["schemas"].count("os-signpost"), 1)
        self.assertIn("metal-gpu-counter-intervals", r["schemas"])
        # the TOC lists the target's environment, whose values may hold control characters (a colour escape)
        env = '<environment><item key="PROMPT_COLOR" value="\x1b[1m"/></environment><processes>'
        toc2 = ins.parse_toc(fixture("toc.xml").replace("<processes>", env, 1))
        self.assertEqual(toc2, toc)

    def test_select_schemas(self):
        schemas = ins.parse_toc(fixture("toc.xml"))["runs"][0]["schemas"]
        got = ins.select_schemas(schemas, ins.DEFAULT_SCHEMAS)
        self.assertEqual(
            got,
            [
                "time-profile",
                "time-sample",
                "gpu-counter-info",
                "gpu-counter-value",
                "metal-gpu-counter-intervals",
                "metal-gpu-counter-profile",
                "metal-gpu-intervals",
                "metal-application-encoders-list",
                "os-signpost",
            ],
        )
        self.assertEqual(ins.select_schemas(schemas, ["metal-gpu-counter-*"]), ["metal-gpu-counter-intervals", "metal-gpu-counter-profile"])

    def test_discover_report_without_xcode(self):
        rep = ins.discover_report("host-a", fixture("discover-no-xcode.txt"), 0)
        self.assertTrue(rep["reachable"])
        self.assertEqual(rep["xcode_select"], "/Library/Developer/CommandLineTools")
        self.assertIsNone(rep["xctrace_version"])
        self.assertIn("unable to find utility", rep["xctrace_error"])
        self.assertEqual(rep["templates"], {})
        self.assertEqual(rep["capture_templates"]["Time Profiler"], False)
        self.assertEqual(rep["devtools_security"], "disabled")
        self.assertEqual(rep["sip"], "enabled")
        self.assertEqual(rep["user_templates"], [])

    def test_discover_unreachable(self):
        rep = ins.discover_report("host-a", "ssh: connect to host host-a port 22: Operation timed out\n", 255)
        self.assertFalse(rep["reachable"])
        self.assertIn("timed out", rep["error"])

    def test_parse_hosts(self):
        with open(os.path.join(HERE, "..", "leo.example.toml")) as f:
            hosts = ins.parse_hosts(f.read())
        self.assertEqual([(h["name"], h["rank"], h["ssh"]) for h in hosts], [("host-a", 0, "host-a"), ("host-b", 1, "host-b")])
        self.assertEqual(hosts[0]["addr"], "10.0.0.1")

    def test_hints(self):
        self.assertIn("refused access", ins.permission_hint("task_for_pid failed: Operation not permitted"))
        self.assertIn("developer tools", ins.permission_hint("Developer Mode is required"))
        self.assertIn("not installed", ins.permission_hint("Cannot find template matching name: GPU Counters"))
        self.assertIsNone(ins.permission_hint("Recording completed. Saving output file..."))

    def test_time_limit(self):
        self.assertEqual(ins.parse_time_limit("20"), 20)
        self.assertEqual(ins.parse_time_limit("20s"), 20)
        self.assertEqual(ins.parse_time_limit("2m"), 120)
        for bad in ("0", "601", "2h", "x"):
            with self.assertRaises(Exception):
                ins.parse_time_limit(bad)


class RankSelection(unittest.TestCase):
    def test_ps_cases(self):
        for line in fixture("ps.txt").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            name, comm, ucomm, command, ok = [x.strip() for x in line.split("|")]
            with self.subTest(name):
                why = ins.check_rank_process(7, comm, ucomm, command)
                self.assertEqual(why is None, ok == "yes", why)

    def launch(self, **over) -> dict:
        doc = json.loads(fixture("launch.json"))
        doc.update(over)
        return doc

    def test_launch_targets(self):
        t, why = ins.launch_targets(self.launch(), None, None)
        self.assertIsNone(why)
        start = ins.parse_utc("2026-12-16T00:00:00Z")
        self.assertEqual(
            t,
            [
                {"rank": 0, "host": "host-a", "ssh": "host-a", "pid": 44340, "rank_dir": "/RUN_DIR/rank0", "not_before": start},
                {"rank": 1, "host": "host-b", "ssh": None, "pid": 73109, "rank_dir": "/RUN_DIR/rank1", "not_before": start},
            ],
        )
        t, why = ins.launch_targets(self.launch(), [1], 1000)
        self.assertEqual([x["rank"] for x in t], [1])

    def test_a_remote_rank_without_an_ssh_alias_is_refused(self):
        for ssh in (None, ""):
            doc = self.launch()
            doc["ranks"][0]["ssh"] = ssh
            self.assertIn("no ssh alias", ins.launch_targets(doc, [0], None)[1])
        doc = self.launch()
        del doc["ranks"][1]["local"]  # not said to be local: needs its alias, never a local lookup
        t, why = ins.launch_targets(doc, [1], None)
        self.assertIsNone(why)
        self.assertEqual(t[0]["ssh"], "host-b")
        del doc["ranks"][1]["ssh"]
        self.assertIn("no ssh alias", ins.launch_targets(doc, [1], None)[1])

    def test_binding_to_the_run(self):
        t = {"pid": 7, "rank_dir": "/20261216T000000Z-prof/rank1", "not_before": 1000.0}
        cwd = "/state/leo/runs/20261216T000000Z-prof/rank1"
        self.assertIsNone(ins.check_binding(t, cwd, "1000"))
        self.assertIn("another run's rank", ins.check_binding(t, "/state/leo/runs/20261215T000000Z-prof/rank1", "1000"))
        self.assertIn("another run's rank", ins.check_binding(t, "", "1000"))
        self.assertIn("before the launch", ins.check_binding(t, cwd, "900"))
        self.assertIsNone(ins.check_binding(t, cwd, str(1000 - ins.START_SLACK_S)))
        self.assertIn("start time", ins.check_binding(t, cwd, ""))

    def test_one_identity_snapshot(self):
        cwd = "/state/leo/runs/20261216T000000Z-prof/rank1"
        lst = "Wed Dec 16 09:00:00 2026"

        def snap(*fields):
            return ins.IDENT_SEP.join(fields)

        def target():
            return {"pid": 7, "rank_dir": "/20261216T000000Z-prof/rank1", "not_before": 1000.0}

        good = snap(lst, "/opt/leo/bin/leo-rank", "leo", "/opt/leo/bin/leo-rank bench", cwd, lst)
        t = target()
        self.assertIsNone(ins.check_snapshot(t, {"ident": good, "start_epoch": "1001"}))
        self.assertEqual((t["ident"], t["command"]), (good, "/opt/leo/bin/leo-rank bench"))
        # every field comes from the one snapshot: Leo-looking fields elsewhere in the output do not count
        mixed = {
            "comm": "/opt/leo/bin/leo-rank",
            "ucomm": "leo",
            "command": "/opt/leo/bin/leo-rank bench",
            "cwd": cwd,
            "ident": snap(lst, "/bin/sleep", "sleep", "/bin/sleep 30", "/elsewhere", lst),
            "start_epoch": "1001",
        }
        t = target()
        self.assertIn("not a leo-rank", ins.check_snapshot(t, mixed))
        self.assertNotIn("ident", t)
        cases = {
            "another run": snap(lst, "/opt/leo/bin/leo-rank", "leo", "/opt/leo/bin/leo-rank", "/elsewhere/rank1", lst),
            "changed while checked": snap(lst, "/opt/leo/bin/leo-rank", "leo", "/opt/leo/bin/leo-rank", cwd, "Thu Dec 17 00:00:00 2026"),
            "not running": snap("", "", "", "", "", ""),
            "fields": snap(lst, "/opt/leo/bin/leo-rank", "leo"),
        }
        for name, ident in cases.items():
            with self.subTest(name):
                t = target()
                self.assertIsNotNone(ins.check_snapshot(t, {"ident": ident, "start_epoch": "1001"}))
                self.assertNotIn("ident", t)
        self.assertIn("before the launch", ins.check_snapshot(target(), {"ident": good, "start_epoch": "10"}))

    def test_same_launch(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "launch.json")
            doc = self.launch()
            targets, _ = ins.launch_targets(doc, None, None)
            for change, want in (
                ({}, None),
                ({"started_at": "2026-12-16T00:10:00Z"}, "started_at"),
                ({"launcher_pid": 1001}, "launcher_pid"),
                ({"phase": "stopped"}, "stopped"),
            ):
                with open(p, "w") as f:
                    json.dump(dict(doc, **change), f)
                why = ins.same_launch(p, doc, targets)
                self.assertTrue(why is None if want is None else want in why, why)
            moved = json.loads(json.dumps(doc))
            moved["ranks"][1]["pid"] = 1
            with open(p, "w") as f:
                json.dump(moved, f)
            self.assertIn("rank 1 changed", ins.same_launch(p, doc, targets))

    def test_launch_refusals(self):
        doc = self.launch()
        self.assertIn("another launch", ins.launch_targets(doc, None, 999)[1])
        self.assertIn("not live", ins.launch_targets(self.launch(phase="stopped"), None, None)[1])
        self.assertIn("not live", ins.launch_targets(self.launch(phase="starting"), None, None)[1])
        self.assertIn("no rank 2", ins.launch_targets(doc, [2], None)[1])
        doc["ranks"][0]["pid"] = None
        self.assertIn("no pid", ins.launch_targets(doc, None, None)[1])
        doc = self.launch()
        doc["ranks"][1]["exit_code"] = 1
        self.assertIn("exited", ins.launch_targets(doc, [1], None)[1])

    def test_wait_launch_refuses_a_stale_record(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "launch.json")
            with open(p, "w") as f:
                json.dump(self.launch(phase="exited"), f)
            t0 = time.monotonic()
            with self.assertRaises(SystemExit) as e, contextlib.redirect_stderr(io.StringIO()):
                ins.wait_launch(p, None, None, 1.0)
            self.assertEqual(e.exception.code, 2)
            self.assertLess(time.monotonic() - t0, 5)
            # a launcher pid that is not running ends the wait at once
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                ins.wait_launch(p, None, 2**22 + 12345, 60.0)
            self.assertLess(time.monotonic() - t0, 10)


class Commands(unittest.TestCase):
    def test_record_options(self):
        self.assertEqual(
            ins.record_options("Metal System Trace", None, ["Metal GPU Counters"], 20),
            ["--template", "Metal System Trace", "--instrument", "Metal GPU Counters", "--time-limit", "20s"],
        )
        self.assertEqual(ins.record_options(None, "/t/x.tracetemplate", [], 5)[:2], ["--template", "/t/x.tracetemplate"])

    def test_runner_remote_quoting(self):
        t = {"rank": 0, "host": "host-a", "ssh": "host-a", "pid": 44340, "ident": "Wed Dec 16 09:00:00 2026|leo|/opt/my bin/leo-rank 'a b'|/r/rank0"}
        c = ins.Capture(t, "rank0-host-a-time-profiler", "/runs/x/instruments")
        argv = c.argv(ins.record_options("Time Profiler", None, [], 10), 60)
        self.assertEqual(argv[: len(ins.SSH_OPTS) + 1], ["ssh", *ins.SSH_OPTS])
        self.assertEqual(argv[-2], "host-a")
        self.assertEqual(
            shlex.split(argv[-1]),
            ["/bin/bash", "-c", ins.RECORD_SCRIPT, "_", "44340", t["ident"], "tmp:rank0-host-a-time-profiler.trace", "60",
             "--template", "Time Profiler", "--time-limit", "10s"],
        )
        t["ssh"] = None
        argv = ins.Capture(t, "s", "/runs/x/instruments").argv(["--template", "T"], 5)
        self.assertEqual(argv[:2], ["/bin/bash", "-c"])
        self.assertEqual(argv[5:7], [t["ident"], "/runs/x/instruments/s.trace"])

    def test_export_argv(self):
        self.assertEqual(
            ins.xpath_argv("a.trace", 1, "time-profile", "a.time-profile.xml"),
            ["xcrun", "xctrace", "export", "--input", "a.trace", "--xpath",
             '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]', "--output", "a.time-profile.xml"],
        )
        self.assertEqual(ins.toc_argv("a.trace", "a.toc.xml")[2:], ["export", "--input", "a.trace", "--toc", "--output", "a.toc.xml"])

    def test_names(self):
        self.assertEqual(ins.slug("Metal System Trace"), "metal-system-trace")
        self.assertEqual(ins.trace_stem("/x/rank1-host-b-time-profiler.trace/"), "rank1-host-b-time-profiler")
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, "r.trace"))
            self.assertEqual(ins.unique_stem(d, "r"), "r-2")
            self.assertEqual(ins.unique_stem(d, "q"), "q")


class FakeRecord(unittest.TestCase):
    """record end to end against a fake rank (a copy of sleep named leo, started as .../leo-rank) and fake xctrace."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="leo-instruments-test.")
        bindir = os.path.join(self.tmp, "bin")
        os.mkdir(bindir)
        shutil.copy("/bin/sleep", os.path.join(bindir, "leo"))
        # a copied system binary runs only once signed again (ad hoc)
        subprocess.run(["codesign", "-f", "-s", "-", os.path.join(bindir, "leo")], check=True, capture_output=True)
        os.symlink("leo", os.path.join(bindir, "leo-rank"))
        self.leo_rank = os.path.join(bindir, "leo-rank")
        self.run_dir = os.path.join(self.tmp, "20261216T000000Z-prof")
        for r in (0, 1):
            os.makedirs(os.path.join(self.run_dir, f"rank{r}"))
        # leoctl starts each rank in <run dir>/rank<r>
        self.rank = subprocess.Popen([self.leo_rank, "120"], cwd=os.path.join(self.run_dir, "rank1"))
        self.rank0 = subprocess.Popen([self.leo_rank, "120"], cwd=os.path.join(self.run_dir, "rank0"))
        self.other = subprocess.Popen(["/bin/sleep", "120"])
        self.log = os.path.join(self.tmp, "xctrace.log")
        self.remote_tmp = os.path.join(self.tmp, "remote-tmp")
        os.mkdir(self.remote_tmp)
        self.env = dict(os.environ)
        os.environ["PATH"] = f"{FAKE_BIN}:/usr/bin:/bin:/usr/sbin:/sbin"
        os.environ["FAKE_XCTRACE_LOG"] = self.log
        os.environ["TMPDIR"] = self.remote_tmp
        # the tool's progress lines, kept out of the test output
        self.quiet = contextlib.ExitStack()
        self.quiet.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.quiet.enter_context(contextlib.redirect_stderr(io.StringIO()))
        time.sleep(0.2)

    def tearDown(self):
        self.quiet.close()
        os.environ.clear()
        os.environ.update(self.env)
        for p in (self.rank, self.rank0, self.other):
            p.kill()
            p.wait()
        shutil.rmtree(self.tmp)

    def args(self, *extra: str, pid: int | None = None):
        return ins.build_parser().parse_args(
            ["record", "--pid", str(pid or self.rank.pid), "--rank", "1", "--run-dir", self.run_dir, "--time-limit", "1", *extra]
        )

    def launch_args(self, ranks: list[dict], *extra: str, started_ago: float = 5.0):
        """A live launch record of this run (its launcher: the `other` sleep) with these ranks."""
        doc = json.loads(fixture("launch.json"))
        doc["run_dir"] = self.run_dir
        doc["launcher_pid"] = self.other.pid
        doc["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - started_ago))
        doc["ranks"] = ranks
        p = os.path.join(self.tmp, "launch.json")
        with open(p, "w") as f:
            json.dump(doc, f)
        return ins.build_parser().parse_args(
            ["record", "--launch-json", p, "--launcher-pid", str(self.other.pid), "--wait", "2", "--time-limit", "1", *extra]
        )

    def rank1_remote(self) -> dict:
        return {"rank": 1, "host": "host-b", "ssh": "fake-host", "local": False, "pid": self.rank.pid, "exit_code": None}

    def rank1_local(self) -> dict:
        return {"rank": 1, "host": "host-b", "ssh": "host-b", "local": True, "pid": self.rank.pid, "exit_code": None}

    def recorder_pids(self) -> list[int]:
        return [pid for pid, a in self.xctrace_calls() if a.startswith("record")]

    def xctrace_calls(self) -> list[tuple[int, str]]:
        if not os.path.exists(self.log):
            return []
        with open(self.log) as f:
            return [(int(x.split(" ", 1)[0]), x.split(" ", 1)[1].strip()) for x in f if x.strip()]

    def meta(self) -> dict:
        d = os.path.join(self.run_dir, "instruments")
        (m,) = [x for x in os.listdir(d) if x.endswith(".metadata.json")]
        with open(os.path.join(d, m)) as f:
            return json.load(f)

    def wait_trace(self, pattern: str) -> None:
        """Waits until the fake recorder has created its .trace directory (a glob pattern). It reports its pid, and logs
        its call, before that: a test that stops it must wait for this first."""
        deadline = time.monotonic() + 20
        while not any(os.path.isdir(p) for p in glob.glob(pattern)):
            if time.monotonic() >= deadline:
                self.fail(f"the fake recorder created no directory {pattern} within 20 s; its calls: {self.xctrace_calls()}")
            time.sleep(0.05)

    def record_once_recording(self, *args, **kw) -> int:
        """ins.record of local ranks, whose time limit starts only once each recorder has created its .trace."""
        real = ins.Capture.start
        errors = []

        def start(c, options, grace):
            real(c, options, grace)
            try:
                self.wait_trace(glob.escape(c.trace))
            except AssertionError as e:
                errors.append(e)  # record() takes it for a failed start: raised again below
                raise

        with unittest.mock.patch.object(ins.Capture, "start", start):
            rc = ins.record(*args, **kw)
        if errors:
            raise errors[0]
        return rc

    def test_ok(self):
        os.environ["FAKE_XCTRACE_MODE"] = "ok"
        self.assertEqual(ins.record(self.args("--template", "Metal System Trace", "--instrument", "Metal GPU Counters")), 0)
        d = os.path.join(self.run_dir, "instruments")
        host = ins.slug(os.uname().nodename.split(".")[0])
        stem = f"rank1-{host}-metal-system-trace"
        self.assertEqual(
            sorted(os.listdir(d)),
            sorted([stem + ".trace", stem + ".toc.xml", stem + ".xctrace.log", stem + ".metadata.json"]),
        )
        m = self.meta()
        self.assertEqual(m["status"], "ok")
        self.assertEqual(m["pid"], self.rank.pid)
        self.assertTrue(m["command"].endswith("/leo-rank 120"))
        self.assertEqual(m["template"], "Metal System Trace")
        self.assertEqual(m["instruments"], ["Metal GPU Counters"])
        self.assertEqual(m["time_limit_s"], 1)
        self.assertEqual(m["xctrace_exit"], 0)
        self.assertEqual(m["xctrace_version"], "xctrace version 99.0 (fake)")
        self.assertRegex(m["start_utc"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertRegex(m["end_utc"], r"^\d{4}-\d\d-\d\dT")
        self.assertTrue(m["local"])
        self.assertEqual(m["toc_summary"]["runs"][0]["template"], "Metal System Trace")
        self.assertIsNone(m["hint"])
        rec = [a for _, a in self.xctrace_calls() if a.startswith("record")]
        self.assertEqual(len(rec), 1)
        self.assertIn(f"--attach {self.rank.pid} --no-prompt --output {d}/{stem}.trace", rec[0])
        self.assertIn("--instrument Metal GPU Counters --time-limit 1s", rec[0])
        # a second capture of the same rank and template gets its own name
        self.assertEqual(ins.record(self.args("--template", "Metal System Trace")), 0)
        self.assertTrue(os.path.isdir(os.path.join(d, stem + "-2.trace")))

    def test_refuses_a_pid_that_is_not_a_rank(self):
        self.assertEqual(ins.record(self.args(pid=self.other.pid)), 2)
        self.assertEqual([a for _, a in self.xctrace_calls() if a.startswith("record")], [])
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "instruments")))
        self.assertTrue(alive(self.other.pid))

    def test_refuses_an_unlisted_template(self):
        self.assertEqual(ins.record(self.args("--template", "GPU Counters")), 2)
        self.assertEqual(ins.record(self.args("--instrument", "No Such Instrument")), 2)
        self.assertEqual([a for _, a in self.xctrace_calls() if a.startswith("record")], [])

    def test_refuses_a_rank_of_another_run(self):
        other_run = os.path.join(self.tmp, "20261215T000000Z-prof")
        os.mkdir(other_run)
        a = ins.build_parser().parse_args(
            ["record", "--pid", str(self.rank.pid), "--rank", "1", "--run-dir", other_run, "--time-limit", "1"]
        )
        self.assertEqual(ins.record(a), 2)
        # the launch record says rank 1 is this pid, but the pid works in another run's dir
        doc = self.rank1_local()
        doc["pid"] = self.rank0.pid
        self.assertEqual(ins.record(self.launch_args([doc])), 2)
        self.assertEqual(self.recorder_pids(), [])

    def test_refuses_a_rank_started_before_the_launch(self):
        self.assertEqual(ins.record(self.launch_args([self.rank1_local()], started_ago=-3600)), 2)
        self.assertEqual(self.recorder_pids(), [])

    def test_launch_record_local_rank(self):
        os.environ["FAKE_XCTRACE_MODE"] = "ok"
        self.assertEqual(ins.record(self.launch_args([self.rank1_local()])), 0)
        m = self.meta()
        self.assertEqual((m["status"], m["local"], m["rank"], m["launch"]["launcher_pid"]), ("ok", True, 1, self.other.pid))

    def test_remote_rank_is_copied_back_then_removed_there(self):
        os.environ["FAKE_XCTRACE_MODE"] = "ok"
        self.assertEqual(ins.record(self.launch_args([self.rank1_remote()])), 0)
        m = self.meta()
        self.assertEqual((m["status"], m["local"], m["ssh"]), ("ok", False, "fake-host"))
        self.assertEqual(m["trace"], "rank1-host-b-time-profiler.trace")
        self.assertTrue(os.path.isfile(os.path.join(self.run_dir, "instruments", m["trace"], "data")))
        self.assertIsNone(m["remote_dir"])
        self.assertEqual(os.listdir(self.remote_tmp), [], "the remote temp dir was not removed")

    def test_failed_copy_back_keeps_the_remote_capture(self):
        os.environ["FAKE_XCTRACE_MODE"] = "ok"
        for mode in ("fail", "short"):
            with self.subTest(mode):
                os.environ["FAKE_RSYNC_MODE"] = mode
                inst = os.path.join(self.run_dir, "instruments")
                shutil.rmtree(inst, ignore_errors=True)
                self.assertEqual(ins.record(self.launch_args([self.rank1_remote()])), 1)
                m = self.meta()
                self.assertEqual(m["status"], "remote-kept")
                self.assertIsNone(m["trace"])
                (kept,) = [d for d in os.listdir(self.remote_tmp) if d.startswith("leo-instruments.")]
                kept = os.path.join(self.remote_tmp, kept)
                self.assertEqual(m["remote_dir"], f"fake-host:{kept}")
                self.assertIn(f"stays on fake-host in {kept}", m["note"])
                self.assertTrue(os.path.isfile(os.path.join(kept, "rank1-host-b-time-profiler.trace", "data")))
                # a partial local copy never takes a capture's name
                names = os.listdir(inst)
                self.assertEqual([x for x in names if x.endswith(".trace") or x.startswith(".")], [], names)
                self.assertIn("rank1-host-b-time-profiler.copy-failed", names)
                self.assertIn("the partial copy is rank1-host-b-time-profiler.copy-failed", m["note"])
                shutil.rmtree(kept)

    def test_an_unreported_end_keeps_the_remote_capture(self):
        # the runner is gone before the recorder reported its end (a lost transport): nothing is copied or removed
        os.environ["FAKE_XCTRACE_MODE"] = "hang"
        os.environ["FAKE_SSH_LOG"] = os.path.join(self.tmp, "ssh.log")
        a = self.launch_args([self.rank1_remote()])
        _, targets = ins.wait_launch(a.launch_json, None, a.launcher_pid, 2)
        (t,) = targets
        self.assertIsNone(ins.preflight(t, "Time Profiler", None, []))
        inst = os.path.join(self.run_dir, "instruments")
        os.makedirs(inst)
        c = ins.Capture(t, "rank1-host-b-time-profiler", inst)
        c.start(ins.record_options("Time Profiler", None, [], 300), 1)
        self.addCleanup(c.request_stop, "test over")
        self.wait_trace(os.path.join(glob.escape(self.remote_tmp), "leo-instruments.*", "rank1-host-b-time-profiler.trace"))
        deadline = time.monotonic() + 20
        while "xctrace_pid" not in c.events() and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertIn("xctrace_pid", c.events(), "the runner did not report its recorder within 20 s")
        os.kill(c.proc.pid, signal.SIGKILL)  # the runner (the fake ssh's bash) dies; the recorder runs on
        c.request_stop("test")
        c.end_runner(10)
        ev = c.events()
        self.assertIn("tmpdir", ev)
        self.assertNotIn("rc", ev)
        m = ins.finish(c, {}, export=True)
        self.assertEqual(m["status"], "remote-kept")
        self.assertIn("end was never reported", m["note"])
        self.assertEqual(m["remote_dir"], f"fake-host:{ev['tmpdir']}")
        self.assertTrue(os.path.isdir(os.path.join(ev["tmpdir"], "rank1-host-b-time-profiler.trace")))
        self.assertEqual(os.listdir(inst), ["rank1-host-b-time-profiler.metadata.json"])
        with open(os.environ["FAKE_SSH_LOG"]) as f:
            self.assertNotIn("rm -rf", f.read())
        # the watchdog still stopped the recorder (stdin closed)
        (pid,) = self.recorder_pids()
        deadline = time.monotonic() + 10
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(alive(pid))

    def test_watchdog_outlives_a_lost_transport(self):
        # stdin and stdout of the runner both gone: the watchdog's writes fail, yet it still escalates to SIGKILL
        os.environ["FAKE_XCTRACE_MODE"] = "ignore-all"
        t = {"rank": 1, "host": "h", "ssh": None, "pid": self.rank.pid, "rank_dir": "/20261216T000000Z-prof/rank1", "not_before": None}
        self.assertIsNone(ins.preflight(t, "Time Profiler", None, []))
        out = os.path.join(self.tmp, "lost.trace")
        p = subprocess.Popen(
            ins.runner_argv(None, ins.RECORD_SCRIPT, [str(t["pid"]), t["ident"], out, "1", "--template", "Time Profiler", "--time-limit", "300s"]),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        pid = None
        try:
            deadline = time.monotonic() + 20
            while not self.recorder_pids() and time.monotonic() < deadline:
                time.sleep(0.1)
            (pid,) = self.recorder_pids()
            self.wait_trace(glob.escape(out))
            p.stdout.close()
            p.stdin.close()
            deadline = time.monotonic() + 15
            while alive(pid) and time.monotonic() < deadline:
                time.sleep(0.1)
            self.assertFalse(alive(pid), "the recorder survived a lost transport")
            self.assertTrue(alive(self.rank.pid))
        finally:
            if pid is not None and alive(pid):
                os.kill(pid, signal.SIGKILL)  # the fake recorder this test started
            p.wait(30)

    def test_a_disconnect_around_the_recorders_start_still_stops_it(self):
        # stdout is gone before the runner writes anything (the reader closed), so the writes right after the
        # recorder starts fail as they would after a disconnect at that point: the runner must live on, start its
        # watchdog, and the watchdog must end the recorder (one that needs SIGKILL) once stdin closes
        os.environ["FAKE_XCTRACE_MODE"] = "ignore-all"
        t = {"rank": 1, "host": "h", "ssh": None, "pid": self.rank.pid, "rank_dir": "/20261216T000000Z-prof/rank1", "not_before": None}
        self.assertIsNone(ins.preflight(t, "Time Profiler", None, []))
        out = os.path.join(self.tmp, "disc.trace")
        r, w = os.pipe()
        os.close(r)
        p = subprocess.Popen(
            ins.runner_argv(None, ins.RECORD_SCRIPT, [str(t["pid"]), t["ident"], out, "1", "--template", "Time Profiler", "--time-limit", "300s"]),
            stdin=subprocess.PIPE,
            stdout=w,
            stderr=w,
            start_new_session=True,
        )
        os.close(w)
        pid = None
        try:
            deadline = time.monotonic() + 20
            while not self.recorder_pids() and time.monotonic() < deadline and p.poll() is None:
                time.sleep(0.1)
            self.assertEqual(len(self.recorder_pids()), 1, "the runner died on a failed write before the recorder started")
            (pid,) = self.recorder_pids()
            self.wait_trace(glob.escape(out))
            time.sleep(0.5)
            self.assertIsNone(p.poll(), "the runner died on a failed write after the recorder started")
            p.stdin.close()
            deadline = time.monotonic() + 15
            while alive(pid) and time.monotonic() < deadline:
                time.sleep(0.1)
            self.assertFalse(alive(pid), "the recorder survived the disconnect")
            p.wait(15)  # the runner ends once its recorder has
            self.assertTrue(alive(self.rank.pid))
        finally:
            if pid is not None and alive(pid):
                os.kill(pid, signal.SIGKILL)  # the fake recorder this test started
            if p.poll() is None:
                p.kill()
            p.wait(30)

    def test_recheck_before_attach(self):
        # the pid is not the process checked before (e.g. pid reuse): nothing is recorded
        t = {"rank": 1, "host": "h", "ssh": None, "pid": self.rank.pid, "ident": "Mon Dec 14 00:00:00 2026|leo|x|/y"}
        os.makedirs(os.path.join(self.run_dir, "instruments"))
        c = ins.Capture(t, "r", os.path.join(self.run_dir, "instruments"))
        c.start(["--template", "Time Profiler", "--time-limit", "1s"], 1)
        c.end_runner(20)
        self.assertIn("no longer the checked process", c.events()["refuse"])
        t["command"] = "x"
        m = ins.finish(c, {}, export=True)
        self.assertEqual(m["status"], "refused")
        self.assertEqual([a for _, a in self.xctrace_calls() if a.startswith("record")], [])

    def test_permission_failure_gives_a_hint(self):
        os.environ["FAKE_XCTRACE_MODE"] = "deny"
        self.assertEqual(ins.record(self.args()), 1)
        m = self.meta()
        self.assertEqual(m["status"], "failed")
        self.assertEqual(m["xctrace_exit"], 1)
        self.assertIsNone(m["trace"])
        self.assertIn("Nothing was changed", m["hint"])
        self.assertTrue(alive(self.rank.pid))

    def test_stuck_recorder_is_stopped_with_sigint(self):
        os.environ["FAKE_XCTRACE_MODE"] = "hang"
        t0 = time.monotonic()
        self.assertEqual(self.record_once_recording(self.args(), start_grace=1.0, stop_grace=2), 1)
        self.assertLess(time.monotonic() - t0, 20)
        m = self.meta()
        self.assertEqual(m["status"], "partial")
        self.assertEqual(m["signals"], ["INT"])
        self.assertEqual(m["xctrace_exit"], 130)
        self.assertTrue(m["trace"].endswith(".partial.trace"))
        self.assertIn("still recording", m["note"])
        for pid, a in self.xctrace_calls():
            if a.startswith("record"):
                self.assertFalse(alive(pid), "the recorder is still running")
        self.assertTrue(alive(self.rank.pid), "the rank was signalled")

    def test_recorder_ignoring_sigint_gets_sigterm(self):
        os.environ["FAKE_XCTRACE_MODE"] = "ignore-int"
        self.assertEqual(self.record_once_recording(self.args(), start_grace=1.0, stop_grace=1), 1)
        m = self.meta()
        self.assertEqual(m["signals"], ["INT", "TERM"])
        self.assertEqual(m["status"], "partial")
        for pid, a in self.xctrace_calls():
            if a.startswith("record"):
                self.assertFalse(alive(pid), "the recorder is still running")
        self.assertTrue(alive(self.rank.pid))

    def test_recorder_ignoring_sigint_and_sigterm_is_killed(self):
        os.environ["FAKE_XCTRACE_MODE"] = "ignore-all"
        self.assertEqual(self.record_once_recording(self.args(), start_grace=1.0, stop_grace=1), 1)
        m = self.meta()
        self.assertEqual(m["signals"], ["INT", "TERM", "KILL"])
        self.assertEqual(m["status"], "partial")
        (pid,) = self.recorder_pids()
        self.assertFalse(alive(pid), "the recorder is still running")
        self.assertTrue(alive(self.rank.pid))

    def test_a_failed_start_stops_the_recorders_already_started(self):
        os.environ["FAKE_XCTRACE_MODE"] = "hang"
        real = ins.Capture.start
        calls = []

        def start(c, options, grace):
            calls.append(c.t["rank"])
            if len(calls) == 2:
                raise OSError("cannot start the second recorder")
            real(c, options, grace)

        ins.Capture.start = start
        try:
            rank0 = dict(self.rank1_local(), rank=0, host="host-a", pid=self.rank0.pid)
            t0 = time.monotonic()
            a = self.launch_args([rank0, self.rank1_local()], "--time-limit", "300")
            self.assertEqual(self.record_once_recording(a, stop_grace=1), 1)
            self.assertLess(time.monotonic() - t0, 60)
        finally:
            ins.Capture.start = real
        d = os.path.join(self.run_dir, "instruments")
        metas = {}
        for x in os.listdir(d):
            if x.endswith(".metadata.json"):
                with open(os.path.join(d, x)) as f:
                    m = json.load(f)
                metas[m["rank"]] = m
        self.assertEqual(metas[0]["signals"], ["INT"])
        self.assertIn("another recorder failed to start", metas[0]["note"])
        self.assertEqual(metas[1]["status"], "failed")
        self.assertIn("not started", metas[1]["note"])
        (pid,) = self.recorder_pids()
        self.assertFalse(alive(pid))
        self.assertTrue(alive(self.rank0.pid) and alive(self.rank.pid))

    def test_sigterm_to_the_tool_stops_its_recorders(self):
        os.environ["FAKE_XCTRACE_MODE"] = "hang"
        p = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "instruments.py"), "record", "--pid", str(self.rank.pid), "--rank", "1",
             "--run-dir", self.run_dir, "--time-limit", "300"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.addCleanup(p.kill)
        self.wait_trace(os.path.join(glob.escape(self.run_dir), "instruments", "*.trace"))
        p.send_signal(signal.SIGTERM)
        out, _ = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 130, out)
        m = self.meta()
        self.assertEqual(m["status"], "partial")
        self.assertIn("interrupted (SIGTERM)", m["note"])
        for pid, a in self.xctrace_calls():
            if a.startswith("record"):
                self.assertFalse(alive(pid))
        self.assertTrue(alive(self.rank.pid))

    def test_dry_run_records_nothing(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(ins.record(self.args("--dry-run")), 0)
        self.assertIn("/bin/bash -c", buf.getvalue())
        self.assertEqual([a for _, a in self.xctrace_calls() if a.startswith("record")], [])
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "instruments")))

    def test_export_schemas(self):
        trace = os.path.join(self.tmp, "r.trace")
        os.mkdir(trace)
        self.assertEqual(ins.main(["export-schemas", trace, "--schema", "metal-gpu-counter-*"]), 0)
        self.assertEqual(
            sorted(x for x in os.listdir(self.tmp) if x.endswith(".xml")),
            ["r.metal-gpu-counter-intervals.xml", "r.metal-gpu-counter-profile.xml", "r.toc.xml"],
        )
        calls = [a for _, a in self.xctrace_calls() if a.startswith("export") and "--xpath" in a]
        self.assertIn('/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-counter-intervals"]', calls[0])


if __name__ == "__main__":
    unittest.main()
