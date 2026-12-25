#!/usr/bin/env python3
"""The focused wrapper's bootstrap lock. Real scripts and flocks; fake cargo, leo-check and lease verification."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
# Bound hangs, not interpreter startup on a busy build host. The probes check ordering with real locks.
HANG_LIMIT = 30

# An exclusive probe on a fresh fd also detects a lock inherited from the wrapper.
PROBE = r'''#!/usr/bin/env python3
import fcntl, os, sys
from pathlib import Path
lock = Path(os.environ['XDG_STATE_HOME']) / 'leo' / 'timed.lock'
mode = 'free'
if lock.exists():
    with lock.open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                mode = 'shared'
            except BlockingIOError:
                mode = 'exclusive'
with open('log', 'a') as log:
    print(Path(sys.argv[0]).name, mode, os.getenv('LEO_TIMED_LOCK', '-'), *sys.argv[1:], file=log)
'''


class GpuTestWrapper(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        tools = self.root / 'tools'
        tools.mkdir()
        for name in ('gpu-test.sh', 'timed-lock.pl'):
            shutil.copy(HERE / name, tools)
        self.state = self.root / 'state' / 'leo'
        self.lock = self.state / 'timed.lock'
        self.gate = self.state / 'timed.lock.gate'
        self.log = self.root / 'log'
        self.cmd = ['bash', str(tools / 'gpu-test.sh'), '-p', 'foo', '--lib']
        self.env = dict(PATH=f"{self.root}:{os.environ['PATH']}", HOME=str(self.root),
                        XDG_STATE_HOME=str(self.state.parent))
        checker = self.root / 'target' / 'debug' / 'leo-check'
        checker.parent.mkdir(parents=True)
        for prog in (self.root / 'cargo', checker):
            prog.write_text(PROBE)
            prog.chmod(0o755)
        ctl = self.root / 'leoctl'
        ctl.write_text('''#!/bin/bash
[ "$*" = "--json lease verify" ] || exit 1
if [ "$LEO_LEASE" = remote ]; then
    echo '{"event":"lease","host":"host-b","hosts":["host-a"]}'
else
    echo '{"event":"lease","host":"host-b","hosts":["host-b"]}'
    [ "$LEO_LEASE" = valid ] || exit 75
fi
''')
        ctl.chmod(0o755)

    def journal(self) -> None:
        (self.state / 'epoch').mkdir(parents=True)
        (self.state / 'epoch' / 'journal').touch()

    def assert_waits_for(self, barrier: Path) -> None:
        self.journal()
        with barrier.open('a') as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            err = self.root / 'stderr'
            with err.open('w') as stderr, subprocess.Popen(self.cmd, env=self.env, stderr=stderr) as p:
                try:
                    # A running lease holds timed.lock alone: the wrapper gets the shared gate
                    # first. A waiting lease holds the gate: the wrapper reports the wait.
                    deadline = time.monotonic() + HANG_LIMIT
                    while p.poll() is None and not self.log.exists():
                        if barrier == self.lock and self.gate.exists():
                            with self.gate.open('a') as gate:
                                try:
                                    fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                except BlockingIOError:
                                    break
                        elif 'waiting for a timed run' in err.read_text():
                            break
                        self.assertLess(time.monotonic(), deadline, 'wrapper never reached the timed gate')
                        time.sleep(0.01)
                    self.assertFalse(self.log.exists(), 'cargo started before release')
                    self.assertIsNone(p.poll(), err.read_text())
                    fcntl.flock(held, fcntl.LOCK_UN)
                    self.assertEqual(p.wait(timeout=HANG_LIMIT), 0, err.read_text())
                finally:
                    # Popen.__exit__ would otherwise wait forever on a stuck wrapper.
                    if p.poll() is None:
                        p.kill()
        self.assertEqual(self.log.read_text().splitlines(), [
            'cargo shared held build --locked -q -p leo --bin leo-check',
            'leo-check free - test ' + ' '.join(self.cmd[2:]),
        ])

    def test_waits_for_running_lease(self) -> None:
        self.assert_waits_for(self.lock)

    def test_waits_for_exclusive_waiter(self) -> None:
        self.assert_waits_for(self.gate)

    def test_eligibility_uses_the_same_timed_bootstrap(self) -> None:
        self.cmd[2:] = ['--eligibility', 'first', 'second']
        self.assert_waits_for(self.lock)

    def test_no_epoch_or_verified_enclosing_lease_never_relocks(self) -> None:
        for env in ({}, {'LEO_LEASE': 'valid'}):
            if env:
                self.journal()
            r = subprocess.run(self.cmd, env={**self.env, **env}, capture_output=True, timeout=HANG_LIMIT)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('cargo free - build', self.log.read_text())
            self.assertFalse(self.lock.exists())
            self.log.unlink()

    def test_unverified_markers_refuse_before_bootstrap(self) -> None:
        self.journal()
        for env in ({'LEO_LEASE': 'invalid'}, {'LEO_LEASE': 'remote'}, {'LEO_TIMED_LOCK': 'held'}):
            with self.subTest(env=env):
                r = subprocess.run(self.cmd, env={**self.env, **env}, text=True, capture_output=True, timeout=HANG_LIMIT)
                self.assertEqual(r.returncode, 75, r.stderr)
                self.assertIn('gpu-test: not run:', r.stderr)
                self.assertFalse(self.log.exists())


if __name__ == '__main__':
    unittest.main()
