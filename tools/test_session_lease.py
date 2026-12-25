#!/usr/bin/env python3
"""Tests of tools/session-lease.sh and of the refusal of every measurement session that sources it: a fake leoctl, a temp
home, no lease and no network. Run: python3 -m unittest discover -s tools -p 'test_*.py'"""
from __future__ import annotations

import calendar
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

TOOLS = Path(__file__).resolve().parent
LEASE = {"schema": 1, "event": "lease", "host": "host-b", "grant": "g", "epoch": "e", "hosts": ["host-a", "host-b"],
         "timed": "exclusive", "shm": "attach", "generation": "ab" * 16, "check": False}
SESSIONS = {
    "batching-session.sh": ["{ws}", "other"],
    "concurrency-session.sh": ["{ws}", "other"],
    "mem-session.sh": ["probe", "{ws}", "other"],
    "power-sweep.sh": ["{ws}", "other"],
    "prefix-cache-sweep.sh": ["{ws}", "other"],
    "prefix-subblock-sweep.sh": ["{ws}", "{ws}", "other"],
}
# Answers `--json lease verify` from $FAKE_LEASE (exit 1 without one) and logs every call.
LEOCTL = """#!/bin/bash
echo "$*" >> "$HOME/calls"
[ "$*" = "--json lease verify" ] && [ -n "${FAKE_LEASE:-}" ] && { printf '%s\\n' "$FAKE_LEASE"; exit 0; }
exit 1
"""


class SessionLease(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        (self.home / "bin").mkdir()
        fake = self.home / "bin" / "leoctl"
        fake.write_text(LEOCTL)
        fake.chmod(0o755)

    def run_bash(self, args, lease=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LEO_", "XDG_"))}
        env |= {"HOME": str(self.home), "PATH": f"{self.home}/bin:{env['PATH']}",
                "LEO_TIMED_LOCK": "held", "LEO_GPU_LOCK": "held"}  # the markers alone are not enough
        if lease is not None:
            env["FAKE_LEASE"] = json.dumps(lease)
        return subprocess.run(["bash", *args], env=env, cwd=TOOLS.parent, text=True, capture_output=True, timeout=30)

    def helper(self, call, lease=None):
        return self.run_bash(["-c", f'source tools/session-lease.sh; {call}'], lease)

    def test_the_lease_it_accepts(self):
        r = self.helper("session_lease leoctl CMD", LEASE)
        self.assertEqual((r.returncode, json.loads(r.stdout), r.stderr), (0, LEASE, ""))

    def test_the_leases_it_refuses(self):
        for change in ({"hosts": ["host-b"]}, {"timed": "none"}, {"timed": "shared"}, {"shm": "none", "generation": None},
                       {"generation": None}, {"schema": 2}, {"event": "status"}):
            with self.subTest(change):
                r = self.helper("session_lease leoctl CMD", LEASE | change)
                self.assertEqual((r.returncode, r.stdout), (2, ""))
                self.assertIn("leoctl acquire --hosts all --timed exclusive --shm attach CMD", r.stderr)

    def test_a_build_that_cannot_verify_the_lease(self):
        self.assertEqual(self.helper('lease_build "$HOME/bin"', LEASE).returncode, 0)
        r = self.helper('lease_build "$HOME/bin"')
        self.assertEqual(r.returncode, 2)
        self.assertIn("cannot sync that build", r.stderr)

    def test_every_session_refuses_first(self):
        for lease in (None, LEASE | {"shm": "none", "generation": None}):
            for name, args in SESSIONS.items():
                with self.subTest(name, lease=lease):
                    (self.home / "calls").unlink(missing_ok=True)
                    r = self.run_bash([f"tools/{name}", *(a.format(ws=TOOLS.parent) for a in args)], lease)
                    self.assertEqual(r.returncode, 2, r.stderr)
                    self.assertIn("leoctl acquire --hosts all --timed exclusive --shm attach --timeout", r.stderr)
                    self.assertIn(name, r.stderr)
                    self.assertEqual((self.home / "calls").read_text(), "--json lease verify\n")
                    self.assertFalse((self.home / ".local").exists(), "nothing is written before the lease is checked")

    def test_the_segment_expiry_of_the_power_sweep(self):
        for stamp, generation, ttl in (("20260102T030405Z", "cd" * 16, 60.5), ("20260102T040506Z", "ab" * 16, 7199.9)):
            run = self.home / "runs" / f"{stamp}-hold-model"
            run.mkdir(parents=True)
            events = [{"event": "evict"}, {"event": "ready", "generation": generation, "ttl_s": ttl}]
            (run / "holder-lo.jsonl").write_text("".join(json.dumps(e, separators=(",", ":")) + "\n" for e in events))
        text = (TOOLS / "power-sweep.sh").read_text()
        body = text[text.index("segment_expiry() {"):text.index("# Stop this invocation's launcher")]
        r = self.run_bash(["-c", f'STATE=$HOME\n{body}\nsegment_expiry {"ab" * 16}; segment_expiry {"ef" * 16}'])
        want = calendar.timegm(time.strptime("20260102T040506Z", "%Y%m%dT%H%M%SZ")) + 7199
        self.assertEqual(r.stdout, f"{want}\n", r.stderr)


if __name__ == "__main__":
    unittest.main()
