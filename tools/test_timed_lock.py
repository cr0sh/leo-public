#!/usr/bin/env python3
"""Tests of how tools/timed-lock.pl waits for the timed-run lock, and that no tools/*.pl waits in a blocking flock. Temp
state dirs, a scrubbed environment and dummy commands only; what the script refuses and how it nests is tested in
crates/leo-lock/src/timed.rs. Run: python3 -m unittest discover -s tools -p 'test_*.py'"""
from __future__ import annotations

import contextlib
import fcntl
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import unittest

from test_check_lock import DEADLINE, HOLD, TIMED_LOCK, LockScriptTest, default_signals, fast_clock, scrubbed_env, \
    try_flock, wait_until

PROMPT = 1.0  # seconds a waiter may take from the release, or a signal, to its command's start, or its end
# Timed-exclusive requests as the lease queue makes them ($ARGV[0] is the path prefix of their files, $ARGV[1] the lock):
# the gate, then the lock, each by a non-blocking try every 20 ms. The alarm ends one whose test died.
OPEN = r"""
use Fcntl qw(:flock);
alarm 60;
open(my $gate, '>>', "$ARGV[1].gate") or die $!;
open(my $lock, '>>', $ARGV[1]) or die $!;
sub nap { select(undef, undef, undef, 0.02) }
"""
# One that runs once it has the lock, until PREFIX.go exists.
REQUEST = OPEN + r"""
nap() until flock($gate, LOCK_EX | LOCK_NB);
nap() until flock($lock, LOCK_EX | LOCK_NB);
close($gate);
""" + HOLD
# One that gives back at once whatever it gets, and tries again for ever.
POLL = OPEN + r"""
open(my $s, '>', "$ARGV[0].started") or die $!;
while (1) {
    if (flock($gate, LOCK_EX | LOCK_NB)) {
        flock($lock, LOCK_UN) if flock($lock, LOCK_EX | LOCK_NB);
        flock($gate, LOCK_UN);
    }
    nap();
}
"""


@contextlib.contextmanager
def exclusive(*paths: str):
    """Holds each of `paths` exclusively, as a timed run holds the lock and a waiting one the gate; a polling request may
    have one for a moment first."""
    def taken(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False

    fds = [os.open(p, os.O_RDWR | os.O_CREAT, 0o644) for p in paths]
    try:
        for p, fd in zip(paths, fds):
            wait_until(lambda: taken(fd), p)
        yield
    finally:
        for fd in fds:
            os.close(fd)


def blocking_flocks(source: str) -> list[str]:
    """The flock calls in perl `source` (comments and double-quoted text aside) that may wait in the kernel."""
    code = re.sub(r'"[^"\n]*"', '""', re.sub(r"(?m)(^|\s)#.*$", "", source))
    calls = [m[0] for m in re.finditer(r"(?<![:\w])flock\b\s*(\([^()]*\))?", code)]
    return [c for c in calls if not re.search(r"\bLOCK_(NB|UN)\b", c)]


class TimedLockTest(LockScriptTest):
    def setUp(self) -> None:
        super().setUp()
        self.gate = self.timed + ".gate"
        self.line = f"waiting for a timed run ({self.timed})\n"

    def spawn(self, name: str, cmd: list[str], **env: str) -> subprocess.Popen:
        with open(self.path(f"{name}.err"), "w") as err:
            p = subprocess.Popen(cmd, env=scrubbed_env(**env), stdout=subprocess.DEVNULL, stderr=err,
                                 start_new_session=True, preexec_fn=default_signals)
        self.procs.append(p)
        return p

    def check(self, name: str, lock: str | None = None, **env: str) -> subprocess.Popen:
        return self.spawn(name, ["perl", TIMED_LOCK, lock or self.timed, *self.held(name)], **env)

    def err(self, name: str) -> str:
        with open(self.path(f"{name}.err")) as f:
            return f.read()

    def started(self, *names: str) -> list[str]:
        return [n for n in names if os.path.exists(self.path(f"{n}.started"))]

    def wait_started(self, *names: str) -> None:
        wait_until(lambda: self.started(*names) == [*names], f"{names} to start")

    def wait_waiting(self, *names: str) -> None:
        wait_until(lambda: all(self.err(n).startswith("waiting for a timed run (") for n in names), f"{names} to wait")

    def finish(self, p: subprocess.Popen, name: str) -> None:
        open(self.path(f"{name}.go"), "w").close()
        self.assertEqual(p.wait(timeout=DEADLINE), 0, self.err(name))

    def holders(self, *args: str) -> str:
        helper = Path(TIMED_LOCK).with_name("timed-holders.pl")
        return subprocess.check_output(["perl", helper, self.timed, *args], text=True,
                                       env=scrubbed_env(PATH="/usr/bin:/bin"), timeout=DEADLINE)

    def leave_child(self, prefix: str = "") -> int:
        # The shell exits; its background child stays up until cleanup, or at most 20 s.
        cmd = prefix + ' /bin/sleep 20 & echo $! > "$1"'
        pid = Path(self.path("pid"))
        p = self.spawn("shell", ["perl", TIMED_LOCK, self.timed, "/bin/sh", "-c", cmd, "sh", pid])
        self.assertEqual(p.wait(timeout=DEADLINE), 0, self.err("shell"))
        child = int(pid.read_text())
        self.addCleanup(os.kill, child, signal.SIGTERM)
        return child

    def test_a_waiter_names_a_background_child_and_not_itself(self) -> None:
        child = self.leave_child()
        with exclusive(self.gate):
            w = self.check("w")
            self.wait_waiting("w")
            self.assertFalse(try_flock(self.timed, fcntl.LOCK_EX))
            report = self.holders()
            self.assertRegex(report, rf"^{child}\tpid {child}, up [\d:-]+, .*/sleep 20 .*starter has ended")
            self.assertEqual(len(report.splitlines()), 1)
            wait_until(lambda: "starter has ended" in self.err("w"), "the waiting wrapper's report")
            self.assertIn(f"the timed lock may be held by pid {child},", self.err("w"))
            self.assertNotIn(f"pid {w.pid},", self.err("w"))
        self.wait_started("w")
        self.finish(w, "w")

    def test_a_stale_markers_probe_never_looks_like_a_holder(self) -> None:
        with exclusive(self.gate):
            w = self.check("w", LEO_TIMED_LOCK="held")
            self.wait_waiting("w")
            with exclusive(self.timed):
                self.assertEqual(self.holders(), "")  # no scan beside a timed run
                report = self.holders("--any")
                self.assertTrue(report.startswith(f"{os.getpid()}\t"), report)
                self.assertNotIn(f"pid {w.pid},", report)
                self.assertNotIn("child process", report)  # w is this process's child

    def test_a_ticket_in_a_holders_tree_is_named(self) -> None:
        queue = Path(self.state, "admission", "queue")
        queue.mkdir(parents=True)
        # The child keeps only the ticket, like a subprocess started with close_fds.
        script = r"""
use Fcntl qw(:flock);
alarm 20;
if (fork) { wait; exit }
use POSIX ();
POSIX::close(3);
open(my $t, '>>', $ARGV[1]) or die $!;
flock($t, LOCK_EX | LOCK_NB) or die $!;
""" + HOLD
        p = self.spawn("queued", ["perl", TIMED_LOCK, self.timed, "perl", "-e", script,
                                  self.path("queued"), queue / f"t.{42:020}"])
        self.wait_started("queued")
        report = self.holders()
        self.assertTrue(report.startswith(f"{p.pid}\t"), report)
        self.assertEqual(len(report.splitlines()), 1)
        self.assertIn("waits in the lease queue itself: ticket 42", report)
        self.finish(p, "queued")

    def test_documented_daemon_command_does_not_keep_the_lock(self) -> None:
        wrapper = Path(TIMED_LOCK)
        line, = [s[2:] for s in wrapper.read_text().splitlines() if s.startswith("# env -u LEO_TIMED_LOCK ")]
        self.assertIn(line, (wrapper.parents[1] / "docs/ops.md").read_text().splitlines())
        child = self.leave_child(line.removesuffix(" CMD..."))
        wait_until(lambda: try_flock(self.timed, fcntl.LOCK_EX), "the daemon to drop the lock")
        os.kill(child, 0)

    def test_signal_during_diagnostics_releases_the_gate_at_once(self) -> None:
        wrapper = Path(self.path("timed-lock.pl"))
        wrapper.write_text(Path(TIMED_LOCK).read_text())
        helper = wrapper.with_name("timed-holders.pl")
        helper.write_text("alarm 10; " + HOLD)
        with exclusive(self.timed):
            w = self.spawn("w", ["perl", wrapper, self.timed, "true"])
            wait_until(lambda: os.path.exists(self.timed + ".started"), "the diagnostic child")
            try:
                w.terminate()  # the helper is still running
                self.assertEqual(w.wait(timeout=PROMPT), -signal.SIGTERM)
                self.assertTrue(try_flock(self.gate, fcntl.LOCK_EX))
            finally:
                Path(self.timed + ".go").touch()

    def test_it_keeps_the_gate_shared_while_it_waits_and_runs_on_release(self) -> None:
        with exclusive(self.timed):
            w = self.check("w")
            self.wait_waiting("w")
            self.assertTrue(try_flock(self.gate, fcntl.LOCK_SH), "other checks cannot wait beside it")
            self.assertFalse(try_flock(self.gate, fcntl.LOCK_EX), "a timed request can get in front of it")
            self.assertEqual(self.started("w"), [])
            t0 = time.monotonic()
        self.wait_started("w")
        self.assertLess(time.monotonic() - t0, PROMPT)
        self.assertFalse(try_flock(self.timed, fcntl.LOCK_EX), "it runs without the lock")
        self.assertTrue(try_flock(self.gate, fcntl.LOCK_EX), "it runs with the gate")
        self.finish(w, "w")
        self.assertEqual(self.err("w"), self.line)

    def test_all_waiters_at_the_lock_run_at_its_release(self) -> None:
        # Each command runs until it is told, so all must get the lock while the first still holds it. The request beside
        # them gives back at once what it gets (one that kept it would rightly make them wait): the bound is the waiters'.
        self.spawn("poll", ["perl", "-e", POLL, self.path("poll"), self.timed])
        self.wait_started("poll")
        names = [f"w{i}" for i in range(4)]
        with exclusive(self.timed):
            waiters = [self.check(n) for n in names]
            self.wait_waiting(*names)
            self.assertEqual(self.started(*names), [])
            t0 = time.monotonic()
        self.wait_started(*names)
        self.assertLess(time.monotonic() - t0, PROMPT)
        for p, n in zip(waiters, names):
            self.finish(p, n)

    def test_all_waiters_at_the_gate_pass_while_the_first_holds_it(self) -> None:
        # The first goes on to wait for its lock, still held, and keeps the gate. The others have the same gate (a link)
        # and a free lock each, so that their commands show that they passed it.
        names = [f"w{i}" for i in range(4)]
        locks = [self.timed] + [self.path(f"{n}.lock") for n in names[1:]]
        for lock in locks[1:]:
            os.symlink(self.gate, lock + ".gate")
        with exclusive(self.timed):
            with exclusive(self.gate):
                waiters = []
                for n, lock in zip(names, locks):
                    waiters.append(self.check(n, lock))
                    self.wait_waiting(n)
                t0 = time.monotonic()
            self.wait_started(*names[1:])
            self.assertLess(time.monotonic() - t0, PROMPT)
            self.assertFalse(try_flock(self.gate, fcntl.LOCK_EX), "the first does not hold the gate")
            self.assertEqual(self.started(names[0]), [])
        for p, n in zip(waiters, names):
            self.finish(p, n)

    def test_a_timed_request_gets_its_turn_after_waiting_checks(self) -> None:
        with exclusive(self.timed):
            checks = [self.check(n) for n in ("c0", "c1")]
            self.wait_waiting("c0", "c1")
            r = self.spawn("r", ["perl", "-e", REQUEST, self.path("r"), self.timed])
        self.wait_started("c0", "c1")
        self.finish(checks[0], "c0")
        self.assertEqual(self.started("r"), [], "it runs beside a check")
        self.finish(checks[1], "c1")
        self.wait_started("r")
        self.finish(r, "r")

    def test_a_signal_ends_a_wait_at_once(self) -> None:
        for where in ("gate", "lock"):
            for sig in (signal.SIGINT, signal.SIGTERM):
                name = f"{where}-{sig.name}"
                with self.subTest(name), exclusive(self.gate if where == "gate" else self.timed):
                    w = self.check(name)
                    self.wait_waiting(name)
                    t0 = time.monotonic()
                    os.killpg(w.pid, sig)
                    self.assertEqual(w.wait(timeout=DEADLINE), -sig)
                    self.assertLess(time.monotonic() - t0, PROMPT)
                    self.assertEqual(self.started(name), [])
                    if where == "lock":
                        self.assertTrue(try_flock(self.gate, fcntl.LOCK_EX), "the gate is still held")

    def test_a_long_wait_says_so_every_minute_on_one_clock_for_both_locks(self) -> None:
        def lines() -> int:
            return self.err("w").count("\n")

        with exclusive(self.timed):
            with exclusive(self.gate):
                w = self.check("w", **fast_clock(self.d))
                wait_until(lambda: lines() > 2, "reminders at the gate")
            wait_until(lambda: not try_flock(self.gate, fcntl.LOCK_EX), "it to have the gate")
            at_gate = lines()
            wait_until(lambda: lines() > at_gate + 2, "reminders at the lock")
        self.wait_started("w")
        self.finish(w, "w")
        self.assertEqual(self.err("w"), self.line + "".join(
            f"still waiting for a timed run ({self.timed}) ({60 * i} s so far)\n" for i in range(1, lines())))

    def test_no_script_waits_in_a_blocking_flock(self) -> None:
        for bad in ("flock($fh, LOCK_EX) or die;", "flock $fh, LOCK_SH;", "flock($fh, LOCK_SH);  # LOCK_NB",
                    'flock($fh, $op) or die "LOCK_NB";'):
            self.assertEqual(len(blocking_flocks(bad)), 1, bad)
        self.assertEqual(blocking_flocks('use Fcntl qw(:flock);\n# flock($a, LOCK_EX)\ndie "flock $p" if flock($a, LOCK_UN);'), [])
        scripts = {p.name: blocking_flocks(p.read_text()) for p in Path(TIMED_LOCK).parent.glob("*.pl")}
        self.assertLessEqual({"timed-lock.pl", "check-lock.pl"}, set(scripts))
        self.assertEqual({n: calls for n, calls in scripts.items() if calls}, {})


if __name__ == "__main__":
    unittest.main()
