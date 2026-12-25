#!/usr/bin/env python3
"""Run the full check's time-sensitive tool tests before letting Cargo start."""
from pathlib import Path
import signal
import sys
import time
import unittest


def cases(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from cases(test)
        else:
            yield test


def partition(suite):
    quiet, parallel = unittest.TestSuite(), unittest.TestSuite()
    for test in cases(suite):
        name = test.id()
        prompt = name.startswith(("test_timed_lock.", "test_check_lock.CheckLockTest.", "test_check_lock.CheckRunTest."))
        if prompt or name == "test_instruments.RankSelection.test_wait_launch_refuses_a_stale_record":
            quiet.addTest(test)
        else:
            parallel.addTest(test)  # includes new modules and discovery errors
    return quiet, parallel


def main(work: Path) -> int:
    # Some tests start children in other sessions. Stop after the active case so its cleanups run.
    cancelled = False
    active = None

    def stop(*_):
        nonlocal cancelled
        cancelled = True
        if active is not None:
            active.stop()

    class Result(unittest.TextTestResult):
        def startTestRun(self):
            nonlocal active
            active = self
            if cancelled:
                self.stop()

        def startTest(self, test):
            (work / "active").write_text(test.id() + "\n")
            super().startTest(test)

    signal.signal(signal.SIGUSR1, stop)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGUSR1, signal.SIGINT, signal.SIGQUIT})
    runner = unittest.TextTestRunner(verbosity=0, failfast=True, resultclass=Result)
    start = time.monotonic()
    quiet, parallel = partition(unittest.defaultTestLoader.discover("tools", pattern="test_*.py"))
    result = runner.run(quiet)
    if cancelled or not result.wasSuccessful():
        return 143 if cancelled else 1

    # Publish a complete duration as the ready signal. The parent reads the second one only after wait.
    (work / "quiet").write_text(f"{time.monotonic() - start:.0f}\n")
    (work / "quiet").rename(work / "ready")
    start = time.monotonic()
    result = runner.run(parallel)
    (work / "tools").write_text(f"{time.monotonic() - start:.0f}\n")
    return 143 if cancelled else int(not result.wasSuccessful())


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
