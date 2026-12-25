#!/usr/bin/env python3
"""Tests of tools/check-lock.pl, the full check's single-flight lock, and of tools/check-run.sh's refusal to run outside
it. Temp state dirs, a scrubbed environment and dummy commands only (they also run inside a real check, which holds the
real locks). Run: python3 -m unittest discover -s tools -p 'test_*.py'"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK_LOCK = os.path.join(HERE, "check-lock.pl")
TIMED_LOCK = os.path.join(HERE, "timed-lock.pl")
CHECK_RUN = os.path.join(HERE, "check-run.sh")
REFUSED = 75
DEADLINE = 10.0  # seconds any single wait in these tests may take before it fails
# The held command's body (see CheckLockTest.held); $ARGV[0] is the path prefix of its files.
HOLD = r"""
my $p = $ARGV[0];
open(my $e, '>', "$p.env") or die "$p.env: $!";
print $e ($ENV{LEO_CHECK_LOCK} // '') . ':' . ($ENV{LEO_CHECK_LOCK_WAIT} // '');
close($e);
open(my $s, '>', "$p.started") or die "$p.started: $!";
close($s);
for (1 .. 1000) { last if -e "$p.go"; select(undef, undef, undef, 0.02) }
"""
# Perl's `time` moves 20 s at each call: a waiting script, which asks once per try, waits a minute in three tries.
FAST_CLOCK = """package FastClock;
my $now = 1000;
BEGIN { *CORE::GLOBAL::time = sub () { $now += 20 } }
1;
"""


def scrubbed_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("LEO_") and k not in ("CHECK_T0", "XDG_STATE_HOME")}
    env.update(extra)
    return env


def wait_until(cond, what: str, timeout: float = DEADLINE) -> None:
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.01)


def default_signals() -> None:
    """Undo ignored or blocked signals inherited from a background runner before exec."""
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, signals)
    for sig in signals:
        signal.signal(sig, signal.SIG_DFL)


def try_flock(path: str, op: int) -> bool:
    """Whether `op` (LOCK_EX or LOCK_SH) on `path` can be taken now; released at once."""
    fd = os.open(path, os.O_RDONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, op | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def fast_clock(d: str) -> dict[str, str]:
    """The environment that runs a perl script by FAST_CLOCK; `d` gets the module."""
    with open(os.path.join(d, "FastClock.pm"), "w") as f:
        f.write(FAST_CLOCK)
    return {"PERL5OPT": f"-I{d} -MFastClock"}


class LockScriptTest(unittest.TestCase):
    """A scratch state dir and the processes a test starts; also for test_timed_lock.py."""

    def setUp(self) -> None:
        self.d = tempfile.mkdtemp(prefix="check-lock-")
        self.addCleanup(shutil.rmtree, self.d, True)
        self.state = os.path.join(self.d, "leo")
        os.mkdir(self.state)
        self.lock = os.path.join(self.state, "check.lock")
        self.timed = os.path.join(self.state, "timed.lock")
        self.procs: list[subprocess.Popen] = []
        self.addCleanup(self.stop_all)

    def stop_all(self) -> None:
        """Kills (whole group) and reaps every process this test started that still runs."""
        procs, self.procs = self.procs, []
        for p in procs:
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGKILL)  # its own group: only what this test started
            p.wait()
            for f in (p.stdout, p.stderr):
                if f:
                    f.close()

    def path(self, name: str) -> str:
        return os.path.join(self.d, name)

    def held(self, name: str) -> list[str]:
        """A command that records its LEO_CHECK_LOCK and LEO_CHECK_LOCK_WAIT in NAME.env, touches NAME.started, then
        runs until NAME.go exists (at most 20 s). One perl process with no children and default signal dispositions,
        so a signal sent once NAME.started exists ends it: no shell that defers SIGINT while it waits for a child
        (bash continues its loop when that child exits normally, as a `sleep` forked just then can)."""
        return ["perl", "-e", HOLD, self.path(name)]


class CheckLockTest(LockScriptTest):
    def start(self, argv: list[str], *, under_timed: bool = False, **env: str) -> subprocess.Popen:
        cmd = ["perl", CHECK_LOCK, self.lock]
        if under_timed:
            cmd += ["perl", TIMED_LOCK, self.timed]
        cmd += argv
        p = subprocess.Popen(cmd, env=scrubbed_env(**env), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             text=True, start_new_session=True, preexec_fn=default_signals)
        self.procs.append(p)
        return p

    def run_now(self, script: str, **env: str) -> subprocess.CompletedProcess:
        """Runs an entrant that must end on its own promptly (refused or passed through)."""
        t0 = time.monotonic()
        r = subprocess.run(["perl", CHECK_LOCK, self.lock, "sh", "-c", script], env=scrubbed_env(**env),
                           capture_output=True, text=True, timeout=DEADLINE)
        self.assertLess(time.monotonic() - t0, 5.0, r)
        return r

    def holder(self, name: str = "a", **env: str) -> subprocess.Popen:
        p = self.start(self.held(name), **env)
        wait_until(lambda: os.path.exists(self.path(f"{name}.started")), f"{name} to start")
        return p

    def finish(self, p: subprocess.Popen, name: str) -> str:
        open(self.path(f"{name}.go"), "w").close()
        _, err = p.communicate(timeout=DEADLINE)
        self.assertEqual(p.returncode, 0, err)
        return err

    def env_of(self, name: str) -> str:
        with open(self.path(f"{name}.env")) as f:
            return f.read()

    def test_a_second_check_is_refused_at_once_with_the_holder(self) -> None:
        a = self.holder()
        self.assertEqual(self.env_of("a"), "held:0")
        r = self.run_now(f'touch "{self.path("b.ran")}"')
        self.assertEqual(r.returncode, REFUSED, r)
        self.assertIn(f"another full check is running (pid {a.pid}, ", r.stderr)
        self.assertIn("LEO_CHECK_WAIT=1", r.stderr)
        self.assertFalse(os.path.exists(self.path("b.ran")))
        self.assertFalse(try_flock(self.lock, fcntl.LOCK_SH), "the holder lost the lock")
        self.finish(a, "a")
        self.assertTrue(try_flock(self.lock, fcntl.LOCK_EX))

    def test_exactly_one_of_racing_checks_runs(self) -> None:
        n = 6
        ps = [self.start(self.held(f"r{i}")) for i in range(n)]
        wait_until(lambda: sum(p.poll() is not None for p in ps) == n - 1, "all but one to be refused")
        running = [i for i, p in enumerate(ps) if p.poll() is None]
        self.assertEqual(len(running), 1)
        for i, p in enumerate(ps):
            if i != running[0]:
                self.assertEqual(p.returncode, REFUSED, p.stderr.read())
        wait_until(lambda: os.path.exists(self.path(f"r{running[0]}.started")), "the winner to start")
        self.assertEqual([os.path.exists(self.path(f"r{i}.started")) for i in range(n)],
                         [i == running[0] for i in range(n)])
        self.finish(ps[running[0]], f"r{running[0]}")

    def test_a_queued_check_waits_without_the_timed_lock_then_runs(self) -> None:
        a = self.holder()
        b = self.start(self.held("b"), under_timed=True, LEO_CHECK_WAIT="1")
        line = b.stderr.readline()
        self.assertTrue(line.startswith(f"waiting for another full check (pid {a.pid}, "), line)
        # while it waits it holds no timed-run lock: an exclusive take (a timed run) gets it
        self.assertTrue(try_flock(self.timed, fcntl.LOCK_EX))
        self.assertFalse(os.path.exists(self.path("b.started")))
        self.finish(a, "a")
        wait_until(lambda: os.path.exists(self.path("b.started")), "b to start")
        self.assertFalse(try_flock(self.lock, fcntl.LOCK_SH))
        self.assertFalse(try_flock(self.timed, fcntl.LOCK_EX), "the queued check runs without the timed lock")
        self.assertTrue(self.env_of("b").startswith("held:"))
        self.finish(b, "b")

    def test_a_queued_check_says_every_minute_who_holds_the_lock(self) -> None:
        with open(self.lock, "w+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write("pid 1, first\n")
            f.flush()
            w = self.start(self.held("w"), LEO_CHECK_WAIT="1", **fast_clock(self.d))
            self.assertEqual([w.stderr.readline() for _ in range(3)], [
                "waiting for another full check (pid 1, first)\n",
                "still waiting for another full check (pid 1, first) (60 s so far)\n",
                "still waiting for another full check (pid 1, first) (120 s so far)\n"])
            f.seek(0)
            f.write("pid 2, other\n")  # another check has it now
            f.flush()
            line, end = "", time.monotonic() + DEADLINE
            while "pid 2" not in line and time.monotonic() < end:  # some lines may have been written before
                line = w.stderr.readline()
            self.assertRegex(line, r"^still waiting for another full check \(pid 2, other\) \(\d+ s so far\)$")
            self.assertFalse(os.path.exists(self.path("w.started")))
            fcntl.flock(f, fcntl.LOCK_UN)
        wait_until(lambda: os.path.exists(self.path("w.started")), "w to start")
        self.assertRegex(self.env_of("w"), r"^held:[1-9]\d*$")
        self.finish(w, "w")

    def test_interrupted_holders_and_waiters_free_the_lock(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            n = sig.name
            with self.subTest(sig=n):
                try:
                    a = self.holder(f"a{n}")
                    w = self.start(self.held(f"w{n}"), LEO_CHECK_WAIT="1")
                    self.assertTrue(w.stderr.readline().startswith("waiting for another full check"))
                    os.killpg(w.pid, sig)
                    w.wait(timeout=DEADLINE)
                    self.assertEqual(w.returncode, -sig)
                    self.assertFalse(os.path.exists(self.path(f"w{n}.started")))
                    self.assertFalse(try_flock(self.lock, fcntl.LOCK_SH), "the holder lost the lock")
                    os.killpg(a.pid, sig)
                    a.wait(timeout=DEADLINE)
                    self.assertEqual(a.returncode, -sig)
                    c = self.holder(f"c{n}")
                    self.finish(c, f"c{n}")
                finally:
                    self.stop_all()  # a failure here leaves nothing that holds the lock for the next subtest

    def test_a_killed_check_frees_the_lock_and_its_line_is_harmless(self) -> None:
        a = self.holder()
        os.killpg(a.pid, signal.SIGKILL)
        a.wait(timeout=DEADLINE)
        with open(self.lock) as f:
            self.assertIn(f"pid {a.pid}, ", f.read())
        c = self.holder("c")
        with open(self.lock) as f:
            stale = f.read()
        self.assertIn(f"pid {c.pid}, ", stale)
        self.assertNotIn(f"pid {a.pid}, ", stale)
        self.finish(c, "c")

    def test_an_unreadable_holder_line_is_tolerated(self) -> None:
        for content in (b"", b"\x00\xff\x1b[2Jgarbage\n", b"x" * 5000):
            with self.subTest(content=content[:12]):
                fd = os.open(self.lock, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    os.write(fd, content)
                    r = self.run_now("true")
                finally:
                    os.close(fd)
                self.assertEqual(r.returncode, REFUSED, r)
                self.assertIn("another full check is running (holder unknown)", r.stderr)

    def test_reentry_takes_nothing_and_a_stale_marker_takes_the_lock(self) -> None:
        a = self.holder()
        r = self.run_now('printf %s "$LEO_CHECK_LOCK"', LEO_CHECK_LOCK="held")
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "held", ""))
        self.finish(a, "a")
        s = self.holder("s", LEO_CHECK_LOCK="held")
        self.assertFalse(try_flock(self.lock, fcntl.LOCK_SH), "a stale marker skipped the lock")
        with open(self.lock) as f:
            self.assertIn(f"pid {s.pid}, ", f.read())
        self.finish(s, "s")

    def test_under_an_exclusive_timed_lock_a_check_takes_nothing(self) -> None:
        a = self.holder()
        fd = os.open(self.timed, os.O_RDONLY | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)  # what acquire or a lease holds for its command
            for env in ({}, {"LEO_CHECK_WAIT": "1"}, {"LEO_GPU_LOCK": "held"}):
                r = self.run_now('printf %s "${LEO_CHECK_LOCK-unset}"', LEO_TIMED_LOCK="held", **env)
                self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "unset", ""), env)
            # with the check lock free it still takes nothing (the check queued behind this run must not wait for it)
            self.finish(a, "a")
            n = self.holder("n", LEO_TIMED_LOCK="held")
            self.assertEqual(self.env_of("n"), ":0")
            self.assertTrue(try_flock(self.lock, fcntl.LOCK_EX), "a nested check took the check lock")
            self.finish(n, "n")
        finally:
            os.close(fd)

    def test_a_lock_holding_caller_is_refused_at_once_even_when_asked_to_wait(self) -> None:
        a = self.holder()
        shared = os.open(self.timed, os.O_RDONLY | os.O_CREAT, 0o644)
        try:
            for timed_shared in (False, True):
                if timed_shared:
                    fcntl.flock(shared, fcntl.LOCK_SH)  # inside another check: the marker set, the lock only shared
                for env in ({"LEO_TIMED_LOCK": "held"}, {"LEO_GPU_LOCK": "held"},
                            {"LEO_LEASE": "0123456789abcdef0123456789abcdef"}):
                    with self.subTest(timed_shared=timed_shared, env=env):
                        r = self.run_now(f'touch "{self.path("b.ran")}"', LEO_CHECK_WAIT="1", **env)
                        self.assertEqual(r.returncode, REFUSED, r)
                        self.assertIn(f"another full check is running (pid {a.pid}, ", r.stderr)
                        self.assertIn("may not wait for it", r.stderr)
                        self.assertNotIn("waiting for another full check", r.stderr)
                        self.assertFalse(os.path.exists(self.path("b.ran")))
        finally:
            os.close(shared)
        self.finish(a, "a")
        # a stale timed marker with the check lock free takes it
        s = self.holder("s", LEO_TIMED_LOCK="held")
        self.assertEqual(self.env_of("s"), "held:0")
        self.assertFalse(try_flock(self.lock, fcntl.LOCK_SH))
        self.finish(s, "s")

    def verify(self, outer: bool, **env: str) -> int:
        cmd = ["perl", CHECK_LOCK, "--verify", self.lock]
        if outer:
            cmd = ["perl", CHECK_LOCK, self.lock] + cmd
        return subprocess.run(cmd, env=scrubbed_env(**env), capture_output=True, timeout=DEADLINE).returncode

    def test_verify(self) -> None:
        self.assertEqual(self.verify(True), 0)
        self.assertEqual(self.verify(False), 1)
        self.assertEqual(self.verify(False, LEO_CHECK_LOCK="held"), 1)  # a stale marker
        self.assertEqual(self.verify(False, LEO_TIMED_LOCK="held"), 1)  # a stale timed marker
        fd = os.open(self.timed, os.O_RDONLY | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            self.assertEqual(self.verify(False, LEO_TIMED_LOCK="held"), 1)  # only shared: another check
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.assertEqual(self.verify(False, LEO_TIMED_LOCK="held"), 0)  # under acquire or a lease
        finally:
            os.close(fd)


class CheckRunTest(unittest.TestCase):
    """tools/check-run.sh with stub cargo, rustc and mktemp first on PATH, which record that they ran."""

    def setUp(self) -> None:
        self.d = tempfile.mkdtemp(prefix="check-run-")
        self.addCleanup(shutil.rmtree, self.d, True)
        self.bin = os.path.join(self.d, "bin")
        os.mkdir(self.bin)
        for tool in ("cargo", "rustc", "mktemp"):
            stub = os.path.join(self.bin, tool)
            with open(stub, "w") as f:
                f.write(f'#!/bin/sh\ntouch "{self.d}/{tool}.ran"\nexit 1\n')
            os.chmod(stub, 0o755)

    def run_check(self, cmd: list[str], **env: str) -> subprocess.CompletedProcess:
        e = scrubbed_env(XDG_STATE_HOME=os.path.join(self.d, "state"), **env)
        e["PATH"] = self.bin + os.pathsep + e.get("PATH", "/usr/bin:/bin")
        t0 = time.monotonic()
        r = subprocess.run(cmd, env=e, capture_output=True, text=True, timeout=DEADLINE)
        self.assertLess(time.monotonic() - t0, 5.0, r)
        return r

    def ran(self) -> list[str]:
        return sorted(t for t in ("cargo", "rustc", "mktemp") if os.path.exists(os.path.join(self.d, f"{t}.ran")))

    def test_run_directly_it_refuses_before_any_work(self) -> None:
        for env in ({}, {"LEO_CHECK_LOCK": "held"}, {"LEO_TIMED_LOCK": "held"}):
            with self.subTest(env=env):
                r = self.run_check(["bash", CHECK_RUN], **env)
                self.assertEqual(r.returncode, 1, r)
                self.assertIn("run the full check with tools/check.sh", r.stderr)
                self.assertEqual(self.ran(), [])

    def test_under_the_lock_it_starts_its_phases(self) -> None:
        state = os.path.join(self.d, "state", "leo")
        os.makedirs(state)
        r = self.run_check(["perl", CHECK_LOCK, os.path.join(state, "check.lock"), "bash", CHECK_RUN])
        self.assertNotIn("run the full check with tools/check.sh", r.stderr)
        self.assertTrue(self.ran(), r)  # its first work (a stub) ran and failed, which ends the run


# Tiny real unittest modules exercise the worker's selection, including a test it has never seen before.
QUIET = ("test_check_lock.CheckLockTest.test_check", "test_check_lock.CheckRunTest.test_run",
         "test_timed_lock.Locks.test_wait", "test_instruments.RankSelection.test_wait_launch_refuses_a_stale_record")
PARALLEL = ("test_check_lock.CheckRunCommandsTest.test_commands", "test_new.New.test_new")
FIXTURE = r'''
import os, signal, subprocess, time, unittest
from pathlib import Path

log = os.environ["STUB_LOG"]

class Case(unittest.TestCase):
    def run(self, result):
        self.result = result
        return super().run(result)

    def until(self, ready):
        end = time.monotonic() + 15
        while not ready():
            self.assertLess(time.monotonic(), end, "fixture timed out")
            time.sleep(.02)

    def probe(self, phase):
        with open(log, "a") as f:
            print("case", self.id(), file=f)
        self.assertNotEqual(signal.getsignal(signal.SIGINT), signal.SIG_IGN)
        if phase == "prep" and (os.getenv("BARRIER") or os.getenv("FAIL_TOOLS") == phase):
            Path(log + ".tools").touch()
            self.until(Path(log + ".cargo").exists)
        if os.getenv("FAIL_TOOLS") == phase:
            self.fail("injected tool failure")
        interrupt = os.getenv("INTERRUPT")
        if interrupt == phase or (phase == "prep" and (interrupt == "tools" or os.getenv("CLIPPY_RC"))):
            # Normally a detached recorder, stopped only by cleanup. For the hang, a child in the group to kill.
            hung = bool(os.getenv("HUNG"))
            child = subprocess.Popen(["sleep", "30"], start_new_session=not hung, close_fds=hung)
            def cleanup():
                child.terminate()
                child.wait(timeout=10)
                Path(log + ".tools.stopped").touch()
            self.addCleanup(cleanup)
            Path(log + ".child").write_text(str(child.pid))
            Path(log + ".tools").write_text(str(os.getpid()))
            if hung:
                time.sleep(20)  # ignore the cooperative stop
            self.until(lambda: self.result.shouldStop)
'''

# Each stub records its name and arguments. A barrier makes the paired commands prove they overlap, without
# timing them. For interrupts each command announces itself only once its TERM handler is ready.
STUB = r"""#!/bin/bash
if [ "${0##*/}" = python3 ] && [ "$1" = tools/check-tools.py ]; then exec /usr/bin/python3 "$@"; fi
printf '%s%s\n' "${0##*/}" "$(for arg in "$@"; do printf ' [%s]' "$arg"; done)" >>"$STUB_LOG"
barrier() {
  touch "$STUB_LOG.$1"
  for ((i=0; i<500; i++)); do
    if [ -e "$STUB_LOG.$2" ] && [ -e "$STUB_LOG.$3" ]; then return; fi
    sleep .02
  done
  exit 7
}
hold() {
  local group=$1
  trap 'touch "$STUB_LOG.$group.stopped"; exit 143' TERM
  echo "$$" >"$STUB_LOG.$group"
  sleep 30
  exit 9
}
if [ "${0##*/}" = cargo ]; then
  case "$*" in
    'nextest --version') exit "${NO_NEXTEST:-0}" ;;
    'fmt --all --check') exit "${FMT_RC:-0}" ;;
    'tree -p leo -e normal,build '*)
      if [ "${INTERRUPT-}" = prep ] || [ "${FAIL_TOOLS-}" = prep ]; then hold cargo; fi
      if [ "${BARRIER-}" = yes ]; then barrier cargo tools cargo; fi ;;
    'tree -p leoctl -e normal,dev --prefix none --locked') exit "${CPU_TREE_RC:-0}" ;;
    'clippy --workspace --all-targets --locked -- -D warnings')
      if [ -n "${CLIPPY_RC-}" ]; then barrier clippy clippy tools; exit "$CLIPPY_RC"; fi ;;
    'nextest list --workspace '*)
      if [ "${INTERRUPT-}" = cargo ]; then hold cargo; fi
      if [ -n "${BUILD_RC-}" ]; then exit "$BUILD_RC"; fi
      if [ -n "${BINS-}" ]; then echo "$BINS"; else echo '{"rust-binaries":{}}'; fi ;;
    'nextest list '*)
      extra=''
      if [ -n "${PEER-}" ]; then extra=',"leo-model":{"testcases":{"m":{"filter-match":{"status":"matches"}}}}'; fi
      echo '{"rust-suites":{"leo":{"testcases":{"a":{"filter-match":{"status":"matches"}}}},"new":{"testcases":{"b":{"filter-match":{"status":"matches"}}}}'"$extra"'}}' ;;
    'nextest run '*)
      root="${CARGO_TARGET_DIR:-target}/nextest"
      if [[ "$*" = *check-peer/check/store.toml* ]]; then root=$root/check-peer; fi
      while [ "$1" != --profile ]; do shift; done
      profile=$2
      case "$profile" in
        check-cpu*) [ -z "${UNDER_GPU_LOCK-}${LEO_GPU_SLOTS-}" ] || exit 3
                    binary=leo; test=a; fail=${CPU_FAIL-} ;;
        *) [ "${UNDER_GPU_LOCK-}" = yes ] || exit 3
           binary=new; test=b; fail=${GPU_FAIL-}
           if [[ "$*" = *'binary_id('* && "$*" != *'not package('* && "$*" = *'model'* ]]; then
             binary=leo-model; test=m; fail=${RECOVERY_FAIL-}
           fi ;;
      esac
      if [ "${INTERRUPT-}" = tests ]; then hold "$profile"; fi
      if [ "${BARRIER-}" = yes ]; then barrier "$profile" check check-cpu; fi
      if [ "${BARRIER-}:${PEER-}" = yes:ok ]; then barrier "$profile" peer peer; fi
      case "$profile" in *-retry) fail=${RETRY_FAIL-} ;; esac
      failure=; rc=0
      if [ -n "$fail" ]; then failure="<failure type=\"$fail\"/>"; rc=100; fi
      report="$root/$profile"
      extra=''
      if [ -n "${PEER-}" ] && [[ "$*" = *'not package('* && "$*" != *'binary_id('* ]]; then
        extra='<testcase classname="leo-model" name="m" timestamp="2026-12-22T10:00:00+00:00" time="1"/>'
      fi
      mkdir -p "$report"
      echo "<testsuites>$extra<testcase classname=\"$binary\" name=\"$test\" timestamp=\"2026-12-22T10:00:00+00:00\" time=\"1.2\">$failure<system-out>running 1 test</system-out><system-err>${TEST_STDERR-}</system-err></testcase></testsuites>" >"$report/junit.xml"
      # a wait inside the test's clock
      if [ -n "${LEO_METAL_GATE_WAITS-}" ]; then
        echo "{\"binary\":\"$binary\",\"test\":\"$test\",\"start\":1797933600.1,\"end\":1797933600.6}" >>"$LEO_METAL_GATE_WAITS"
      fi
      exit "$rc" ;;
  esac
fi
if [ "${0##*/}" = python3 ] && [ "$1" = -c ]; then exec /usr/bin/python3 "$@"; fi
if [ "${0##*/}" = python3 ] && [ "$1" = tools/nextest-report.py ]; then exec /usr/bin/python3 "$@"; fi
if [ "${0##*/}" = python3 ] && [ "$1" = tools/check-stage.py ]; then
  if [ "$2" = --pin-tree ]; then
    if [ -n "${NO_WEIGHT-}" ]; then echo 'weights not resident'; exit 1; fi
    touch "$3/tree"; exit
  fi
  if [ "$2" = --pin-build ]; then
    [ -e "$3/tree" ] && [ -e "$4/bins.json" ] && [ -e "$4/cargo.json" ] || exit 4
    cp "${CARGO_TARGET_DIR:-target}/debug/leo-check" "$3/leo-check" || exit 4
    exit "${PIN_RC:-0}"
  fi
  [ "${UNDER_GPU_LOCK-}" = yes ] || exit 3
  exec /usr/bin/python3 "$@"
fi
if [ "${0##*/}" = leoctl ]; then
  echo "quiet: throttle ${THROTTLE:-none}" >&2
  if [ "$*" = 'quiet status --json' ]; then
    echo "{\"schema\":1,\"event\":\"quiet_status\",\"throttle\":\"${THROTTLE:-none}\"}"
    exit "${QUIET_RC:-0}"
  fi
fi
if [ "${0##*/}" = warm-test-gpu ]; then
  [ "${UNDER_GPU_LOCK-}" = yes ] || exit 3
  exit "${WARM_RC:-0}"
fi
if [ "${0##*/}" = leo-check ]; then
  if [ "$1" = audit ]; then
    case "$2" in *bad) echo "$2: holds the workspace path"; exit 1 ;; *) echo "$2: clean"; exit 0 ;; esac
  fi
  if [ "$1" = routine ]; then
    peer=$5
    [[ "$peer" = "$TMPDIR"/leo-check.*/peer && "$0" = "$peer/leo-check" ]] || exit 5
    [[ "$2" = --store && "$3" = /*/nextest/check && "$4" = --work ]] || exit 5
    /usr/bin/python3 -c 'import os
for name in ("check", "timed"):
    fd = int(os.environ[f"LEO_{name.upper()}_LOCK_FD"])
    assert os.path.samestat(os.fstat(fd), os.stat(os.environ["XDG_STATE_HOME"] + "/leo/" + name + ".lock"))' || exit 5
    [ "$(cat "$peer/filter")" = '(binary_id(/^leo\-model$/) and test(/^(m)$/))' ] || exit 5
    if [ "${INTERRUPT-}" = tests ]; then hold peer; fi
    if [ "${BARRIER-}" = yes ]; then barrier peer check check-cpu; fi
    if [ "$PEER" = setup ] || [ "$PEER" = ambiguous ]; then
      if [ "$PEER" = ambiguous ]; then touch "$peer/events"; fi
      trap '' TERM
      echo "$$" >"$STUB_LOG.setup"
      sleep 30 & echo "$!" >"$STUB_LOG.ssh"
      wait; exit 4
    fi
    mv "$peer/preparing" "$peer/controller" || exit 5
    case "$PEER" in
      deadline) trap '' TERM; sleep 30; exit 4 ;;
      missing) exit 0 ;;
      recover) echo 'stop confirmed' >"$peer/local"; exit 0 ;;
      short) echo 'not proof' >"$peer/local"; exit 75 ;;
      mixed) echo 'not proof' >"$peer/local" ;;
      unconfirmed) exit 9 ;;
    esac
    failure=; rc=0
    if [ -n "${PEER_FAIL-}" ]; then failure="<failure type=\"$PEER_FAIL\"/>"; rc=100; fi
    echo "<testsuites><testcase classname=\"leo-model\" name=\"m\" timestamp=\"2026-12-22T11:00:00+00:00\" time=\"1\">$failure<system-out>running 1 test</system-out><system-err/></testcase></testsuites>" >"$peer/junit.xml"
    : >"$peer/metal-gate-waits"
    echo '1 183.45 70000000000' >"$peer/gpu-stats"
    printf 'peer used 183 s of its 240 s limit' >"$peer/slow"
    exit "$rc"
  fi
  [ "$1" = gpu-lock ] || exit 2
  shift
  export UNDER_GPU_LOCK=yes LEO_GPU_SLOTS=2
  echo '2 3.45 73000000000' >"$LEO_CHECK_GPU_STATS" || exit 4
  exec "$@"
fi
exit 0
"""


def gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True


class CheckRunCommandsTest(LockScriptTest):
    """Run check.sh and both real lock wrappers in a scratch tree with stub tools and binaries."""

    def setUp(self) -> None:
        super().setUp()
        self.repo = os.path.join(self.d, "repo")
        tools = Path(self.repo) / "tools"
        tools.mkdir(parents=True)
        for f in ("check.sh", "check-lock.pl", "timed-lock.pl", "check-run.sh", "check-session.pl",
                  "check-tools.py", "check-stage.py", "nextest-report.py"):
            shutil.copy(Path(HERE) / f, tools)
        (tools / "fixture.py").write_text(FIXTURE)
        for case in QUIET + PARALLEL:
            module, cls, method = case.split(".")
            phase = "quiet" if case in QUIET else "prep"
            with (tools / f"{module}.py").open("a") as f:
                f.write(f"from fixture import Case\nclass {cls}(Case):\n    def {method}(self): self.probe('{phase}')\n")
        self.bin = os.path.join(self.d, "bin")
        os.mkdir(self.bin)
        stubs = [os.path.join(self.bin, t) for t in ("cargo", "leoctl", "python3")]
        stubs.append(os.path.join(self.repo, "target", "debug", "examples", "prepare-test-fixtures"))
        stubs.append(os.path.join(self.repo, "target", "debug", "examples", "warm-test-gpu"))
        stubs.append(os.path.join(self.repo, "target", "debug", "leo-check"))
        for stub in stubs:
            os.makedirs(os.path.dirname(stub), exist_ok=True)
            with open(stub, "w") as f:
                f.write(STUB)
            os.chmod(stub, 0o755)

    def commands(self, expected=0, *, sig=None, stopped=(), **env: str) -> list[str]:
        log = tempfile.mktemp(prefix="log-", dir=self.d)
        e = scrubbed_env(XDG_STATE_HOME=self.d, TMPDIR=self.d, STUB_LOG=log, **env)
        if "CARGO_TARGET_DIR" not in env:
            e.pop("CARGO_TARGET_DIR", None)
        e["PATH"] = self.bin + os.pathsep + "/usr/bin:/bin"
        lone = env.get("INTERRUPT") in ("cargo", "tools")
        if lone:
            e["SHELLOPTS"] = "xtrace"  # observe the blocking wait, rather than guessing when the other side finished
        cmd = ["bash", os.path.join(self.repo, "tools", "check.sh")]
        # A pipe would make communicate() wait for leaked children too. Probe as soon as the parent exits.
        with open(log + ".output", "w+") as output:
            proc = subprocess.Popen(cmd, env=e, stdout=output, stderr=output,
                                    start_new_session=True, preexec_fn=default_signals)
            self.procs.append(proc)
            if sig is not None:
                markers = [Path(f"{log}.{g}") for g in stopped]
                wait_until(lambda: all(m.exists() and m.stat().st_size for m in markers), f"{stopped} to start")
                if lone:
                    session = os.getsid(int(markers[0].read_text()))
                    wait_until(lambda: f"+ wait {session}\n" in Path(output.name).read_text(), f"wait for {session}")
                self.assertFalse(try_flock(self.lock, fcntl.LOCK_SH))
                self.assertTrue(try_flock(self.timed, fcntl.LOCK_SH))
                self.assertFalse(try_flock(self.timed, fcntl.LOCK_EX))
                if sig == signal.SIGKILL:
                    os.killpg(proc.pid, sig)  # no opportunity for the shell to run its traps
                else:
                    proc.send_signal(sig)  # parent only: the check must stop the workers
            proc.wait(timeout=10 if env.get("HUNG") else 25)
            output.seek(0)
            self.stderr = output.read()
        self.assertEqual(proc.returncode, expected, self.stderr)
        names = stopped + (("child",) if "tools" in stopped else ())
        pids = [int(Path(f"{log}.{name}").read_text()) for name in names]
        if sig == signal.SIGKILL:
            # The orphaned sessions see parent death asynchronously.
            wait_until(lambda: all(gone(pid) for pid in pids) and try_flock(self.lock, fcntl.LOCK_EX)
                       and try_flock(self.timed, fcntl.LOCK_EX), f"PIDs {pids} and both locks to be released", timeout=6)
        else:
            self.assertTrue(try_flock(self.lock, fcntl.LOCK_EX))
            self.assertTrue(try_flock(self.timed, fcntl.LOCK_EX))
            for pid in pids:
                self.assertTrue(gone(pid), f"pid {pid} survived the check")
            times = dict(re.findall(r"(?m)^  (.+): (\d+) s$", self.stderr))
            self.assertEqual(int(times["timed-run lock wait"]) + int(times["timed-run lock held"]),
                             int(times["whole check"]), self.stderr)
        if not env.get("HUNG"):
            for group in stopped:
                self.assertTrue(os.path.exists(f"{log}.{group}.stopped"), self.stderr)
        lines = Path(log).read_text().splitlines()
        self.cases = [line[5:] for line in lines if line.startswith("case ")]
        if env.get("BARRIER"):
            tree = next(i for i, line in enumerate(lines) if line.startswith("cargo [tree]"))
            for case in QUIET:
                self.assertIn("case " + case, lines[:tree])
        return sorted(lines)

    def test_interrupt_stops_the_workers_and_their_children(self):
        for phase, groups in (("quiet", ("tools",)), ("prep", ("tools", "cargo")), ("cargo", ("cargo",)),
                              ("tools", ("tools",)), ("tests", ("check", "check-cpu", "peer"))):
            signals = (signal.SIGTERM, signal.SIGKILL)
            if phase not in ("cargo", "tools"):
                signals += (signal.SIGINT, signal.SIGHUP)
            for sig in signals:
                with self.subTest(phase=phase, signal=sig):
                    status = -sig if sig == signal.SIGKILL else 143
                    out = self.commands(expected=status, sig=sig, stopped=groups, INTERRUPT=phase,
                                        PEER="ok" if phase == "tests" else "")
                    if "tools" in groups:
                        self.assertEqual(len(self.cases), 1 if phase == "quiet" else len(QUIET) + 1)
                    if phase != "tests":
                        self.assertNotIn("prepare-test-fixtures", out)
                        self.assertNotIn("(exit ", self.stderr)

    def test_failed_cargo_cannot_wait_forever_for_a_hung_tool(self):
        session = Path(self.repo) / "tools/check-session.pl"
        script = session.read_text()
        self.assertIn("my $tool_grace = 45;", script)
        session.write_text(script.replace("my $tool_grace = 45;", "my $tool_grace = 1;"))
        self.commands(expected=23, stopped=("tools",), CLIPPY_RC="23", HUNG="yes")
        self.assertIn(f"{self.cases[-1]} still running after 1 s", self.stderr)
        self.assertRegex(self.stderr, r"tools tests: \d+ s \(stopped\)")

    def test_format_failure_stops_before_parallel_work(self):
        out = self.commands(expected=21, FMT_RC="21")
        self.assertEqual(out, ["cargo [fmt] [--all] [--check]", "cargo [nextest] [--version]"])
        self.assertRegex(self.stderr, r"fmt: \d+ s \(exit 21\)")

    def test_preparation_failures_stop_before_the_gpu_group(self):
        for stage, code, env in (("tools tests, quiet", 1, {"FAIL_TOOLS": "quiet"}),
                                 ("build", 24, {"BUILD_RC": "24"}),
                                 ("CPU dependencies", 25, {"CPU_TREE_RC": "25"})):
            with self.subTest(stage=stage):
                out = self.commands(expected=code, **env)
                self.assertRegex(self.stderr, rf"{stage}: \d+ s \(exit {code}\)")
                self.assertFalse(any(c.startswith(("leo-check", "prepare-test-fixtures", "cargo [nextest] [run]"))
                                     for c in out), out)
                if env.get("FAIL_TOOLS"):
                    self.assertEqual(len(self.cases), 1)
                    self.assertFalse(any(c.startswith("cargo [tree]") for c in out))

    def test_failed_tool_stops_live_cargo(self):
        out = self.commands(expected=1, stopped=("cargo",), FAIL_TOOLS="prep")
        self.assertIn("injected tool failure", self.stderr)
        self.assertEqual(len(self.cases), len(QUIET) + 1)
        self.assertRegex(self.stderr, r"tools tests: \d+ s \(exit 1\)")
        self.assertRegex(self.stderr, r"production feature gate: \d+ s \(stopped\)")
        self.assertFalse(any(c.startswith(("cargo [test]", "leo-check")) for c in out))

    def test_failed_clippy_stops_live_tool_worker_after_cleanup(self):
        out = self.commands(expected=23, stopped=("tools",), CLIPPY_RC="23")
        self.assertEqual(len(self.cases), len(QUIET) + 1)
        self.assertRegex(self.stderr, r"clippy: \d+ s \(exit 23\)")
        self.assertRegex(self.stderr, r"tools tests: \d+ s \(stopped\)")
        self.assertFalse(any(c.startswith(("cargo [nextest] [list]", "leo-check")) for c in out))

    def test_workspace_run_without_matching_model_tests(self):
        out = self.commands(BARRIER="yes")
        self.assertNotIn("LEO_CHECK_REMOTE", self.stderr)
        self.assertIn("quiet: throttle none", self.stderr)
        for stage in ("fmt", "tools tests, quiet", "tools tests", "wait for tools tests", "production feature gate",
                      "leoctl unit tests, production", "clippy, production", "clippy", "build", "CPU dependencies",
                      "host audit", "prepare test fixtures", "doctests"):
            self.assertRegex(self.stderr, rf"(?m)^  {stage}: \d+ s$")
        self.assertCountEqual(self.cases[:len(QUIET)], QUIET)
        self.assertCountEqual(self.cases[len(QUIET):], PARALLEL)
        self.assertIn("cargo [clippy] [-p] [leoctl] [-p] [leo] [--locked] [--] [-D] [warnings]", out)
        self.assertIn("cargo [clippy] [--workspace] [--all-targets] [--locked] [--] [-D] [warnings]", out)
        self.assertIn("cargo [test] [--workspace] [--doc] [--locked]", out)
        self.assertIn("prepare-test-fixtures", out)
        self.assertIn("cargo [nextest] [list] [--workspace] [--locked] [--list-type] [binaries-only] [--message-format] [json]", out)
        self.assertIn("cargo [metadata] [--locked] [--format-version] [1]", out)
        runs = [c for c in out if c.startswith("cargo [nextest] [run]")]
        self.assertEqual(len(runs), 2)
        cpu, gpu = runs
        self.assertIn("[--profile] [check-cpu]", cpu)
        self.assertIn("[--profile] [check]", gpu)
        self.assertIn("[--test-threads] [2]", gpu)  # the slots the holder chose
        self.assertNotIn("--test-threads", cpu)
        self.assertIn(f"[{self.repo}/target/nextest/check/bins.json]", cpu)
        self.assertIn(f"[{self.repo}/target/nextest/check/staged.json]", gpu)
        self.assertEqual(gpu.split("[-E] ")[1], "[not " + cpu.split("[-E] [")[1])
        self.assertIn("GPU staging:", self.stderr)
        self.assertIn("warm-test-gpu [--workers] [2]", out)
        self.assertIn("GPU warmup:", self.stderr)
        self.assertIn("2 distinct tests", self.stderr)
        self.assertIn("GPU peer: not used (no matching model tests)", self.stderr)

    def test_peer_starts_beside_both_groups_and_the_filters_are_complements(self):
        out = self.commands(BARRIER="yes", PEER="ok", LEO_CHECK_REMOTE="1")
        self.assertIn("GPU peer: used", self.stderr)
        self.assertIn("GPU peer: 1 tests, span 1.000 s, sum 1.000 s, 1 slots, holder 183.45 s, "
                      "lowest available 70.00 GB", self.stderr)
        self.assertIn("WARNING: peer used 183 s of its 240 s limit", self.stderr)
        self.assertIn("2 slots, holder 3.45 s, lowest available 73.00 GB", self.stderr)
        self.assertIn("3 distinct tests", self.stderr)
        gpu = next(c for c in out if c.startswith("cargo [nextest] [run]") and "[check]" in c)
        self.assertIn(r" and not (binary_id(/^leo\-model$/) and test(/^(m)$/))]", gpu)
        self.assertEqual(sum(c.startswith("leo-check [routine]") for c in out), 1)
        self.assertFalse(list(Path(self.d).glob("leo-check.*")))

    def test_off_switches_and_failed_pin_keep_all_tests_local(self):
        for reason, opts in (("LEO_CHECK_REMOTE=0", {"LEO_CHECK_REMOTE": "0"}),
                             ("power throttling on", {"THROTTLE": "40"}),
                             ("power throttling unknown", {"QUIET_RC": "1"}),
                             ("weights not resident", {"NO_WEIGHT": "yes"}),
                             ("cannot pin build", {"PIN_RC": "4"}), ("check-local set", {"LEO_CHECK_REMOTE": "1"})):
            if reason == "check-local set":
                (Path(self.state) / "check-local").touch()
            out = self.commands(PEER="ok", **opts)
            self.assertNotIn("leo-check [routine]", "\n".join(out))
            self.assertEqual(out.count("warm-test-gpu [--workers] [2]"), 1)
            self.assertIn(f"GPU peer: not used ({reason})", self.stderr)
            self.assertIn("3 distinct tests", self.stderr)

    def test_recovery_is_separate_and_runs_only_reserved_tests(self):
        out = self.commands(PEER="recover")
        self.assertIn("GPU peer: local recovery (stop confirmed)", self.stderr)
        self.assertIn("GPU recovery: 1 tests", self.stderr)
        self.assertIn("3 distinct tests", self.stderr)
        self.assertEqual(out.count("warm-test-gpu [--workers] [2]"), 2)
        recovery = [c for c in out if c.startswith("cargo [nextest] [run]") and "check-peer/check/store.toml" in c]
        self.assertEqual(len(recovery), 1)
        self.assertTrue(recovery[0].endswith(r"[-E] [(binary_id(/^leo\-model$/) and test(/^(m)$/))]"))

    def test_only_timeout_retries_locally_after_peer_failure(self):
        out = self.commands(PEER="ok", PEER_FAIL="test timeout")
        retry = [c for c in out if c.startswith("cargo [nextest] [run]") and "[check-retry]" in c]
        self.assertEqual(len(retry), 1)
        self.assertTrue(retry[0].endswith(r"[-E] [(binary_id(/^leo\-model$/) and test(/^m$/))]"))
        self.assertIn("timeout retried", self.stderr)
        self.assertEqual(sum(c.startswith("leo-check [routine]") for c in out), 1)
        out = self.commands(expected=1, PEER="ok", PEER_FAIL="test failure")
        self.assertIn("failure  leo-model m", self.stderr)
        self.assertNotIn("retrying", self.stderr)

    def test_no_recovery_on_missing_mixed_or_failing_peer(self):
        for mode, rc in (("missing", 1), ("mixed", 1), ("short", 75), ("unconfirmed", 9)):
            with self.subTest(mode=mode):
                stale = Path(self.repo) / "target/nextest/check-peer/check"
                stale.mkdir(parents=True, exist_ok=True)
                (stale / "junit.xml").write_text("stale")
                out = self.commands(expected=rc, PEER=mode)
                self.assertEqual(sum(c.startswith("cargo [nextest] [run]") for c in out), 2)
                self.assertFalse((stale / "junit.xml").exists())

    def shorten_peer_limits(self):
        session = Path(self.repo) / "tools/check-session.pl"
        script = session.read_text()
        self.assertIn("my $peer_limit = 540;", script)
        session.write_text(script.replace("my $peer_limit = 540;", "my $peer_limit = 2;")
                           .replace("my $setup_limit = 90;", "my $setup_limit = 1;"))

    def test_hung_setup_group_stops_before_local_recovery(self):
        self.shorten_peer_limits()
        out = self.commands(PEER="setup", HUNG="yes", stopped=("setup", "ssh"))
        self.assertIn("GPU peer: local recovery (peer setup deadline (1 s))", self.stderr)
        self.assertIn("3 distinct tests", self.stderr)
        self.assertEqual(sum("check-peer/check/store.toml" in c and c.startswith("cargo [nextest] [run]")
                             for c in out), 1)

    def test_setup_deadline_never_overrules_admission_evidence(self):
        self.shorten_peer_limits()
        out = self.commands(expected=1, PEER="ambiguous", HUNG="yes", stopped=("setup", "ssh"))
        self.assertNotIn("local recovery", self.stderr)
        self.assertEqual(sum(c.startswith("cargo [nextest] [run]") for c in out), 2)

    def test_peer_deadline_kills_a_hung_controller_and_fails(self):
        self.shorten_peer_limits()
        self.commands(expected=1, PEER="deadline")
        self.assertIn("stop not confirmed, no recovery", self.stderr)

    def test_custom_cargo_target_dir_is_also_the_nextest_store(self):
        root = Path(self.repo) / "custom target"
        (Path(self.repo) / "target").rename(root)
        out = self.commands(CARGO_TARGET_DIR=root.name, GPU_FAIL="test timeout")
        config = root / "nextest/check/store.toml"
        self.assertIn(f'dir = "{root}/nextest"', config.read_text())
        for command in (c for c in out if c.startswith("cargo [nextest] [run]")):
            self.assertIn(f"[--tool-config-file] [leo-check:{config}]", command)
        self.assertFalse((Path(self.repo) / "target").exists())

    def test_missing_nextest_stops_before_build(self):
        self.assertEqual(self.commands(expected=1, NO_NEXTEST="1"), ["cargo [nextest] [--version]"])
        self.assertIn("cargo-nextest is required", self.stderr)
        self.assertIn("cargo install cargo-nextest", self.stderr)

    def test_a_gpu_executable_bound_to_this_host_stops_before_the_tests(self):
        bins = {"leo::x": "/b/cpu-bad", "new": "/b/new good", "new::y": "/b/new bad"}
        listed = {"rust-binaries": {name: {"binary-path": path} for name, path in bins.items()}}
        out = self.commands(expected=1, BINS=json.dumps(listed))
        self.assertEqual([c for c in out if c.startswith("leo-check")],
                         ["leo-check [audit] [/b/new bad]", "leo-check [audit] [/b/new good]"])
        self.assertIn("/b/new bad: holds the workspace path", self.stderr)
        self.assertNotIn("clean", self.stderr)
        self.assertIn("cannot run on the other host", self.stderr)
        self.assertFalse(any(c.startswith("cargo [nextest] [run]") for c in out))

    def test_failed_warmup_stops_before_gpu_nextest(self):
        out = self.commands(expected=4, WARM_RC="4")
        self.assertIn("warm-test-gpu [--workers] [2]", out)
        self.assertFalse(any(c.startswith("cargo [nextest] [run]") and "[check]" in c for c in out))

    def test_nextest_failure_reports_and_fails(self):
        out = self.commands(expected=1, CPU_FAIL="test failure")
        self.assertTrue(any("nextest-report.py" in c for c in out))
        self.assertTrue(any("[check]" in c and c.startswith("cargo [nextest] [run]") for c in out))
        self.assertEqual(sum(c.startswith("cargo [nextest] [run]") for c in out), 2)
        self.assertNotIn("retrying", self.stderr)

    def test_each_gpu_group_run_reports_only_its_own_gate_waits(self):
        for profile in ("check", "check-cpu", "check-retry"):
            stale = Path(self.repo) / "target/nextest" / profile / "metal-gate-waits"
            stale.parent.mkdir(parents=True)
            stale.write_text("stale\n")
        self.commands(CPU_FAIL="test timeout", GPU_FAIL="test timeout")
        self.assertIn("2 tests, sum 1.000 s, longest 0.500 s  new b", self.stderr)
        self.assertRegex(self.stderr, r"0\.700 s  GPU  pass  new b  \(\+0\.500 s gate wait\)")
        self.assertEqual((Path(self.repo) / "target/nextest/check-cpu/metal-gate-waits").read_text(), "stale\n")

    def test_both_timeouts_retry_once_without_another_warmup(self):
        out = self.commands(CPU_FAIL="test timeout", GPU_FAIL="test timeout", TEST_STDERR="CLOSE B=2")
        self.assertEqual(out.count("warm-test-gpu [--workers] [2]"), 1)
        retries = [c for c in out if c.startswith("cargo [nextest] [run]") and "-retry]" in c]
        self.assertEqual(len(retries), 2)
        self.assertIn("[check-cpu-retry]", retries[0])
        self.assertIn("binary_id(/^leo$/) and test(/^a$/)", retries[0])
        self.assertIn("[check-retry]", retries[1])
        self.assertIn("[--test-threads] [2]", retries[1])
        self.assertIn("binary_id(/^new$/) and test(/^b$/)", retries[1])
        self.assertIn("timeout retried", self.stderr)
        self.assertIn("2 distinct tests", self.stderr)

    def test_panic_before_a_timeout_cannot_turn_green(self):
        out = self.commands(expected=1, GPU_FAIL="test timeout", TEST_STDERR="rank 1: thread panicked at src/lib.rs:4")
        self.assertNotIn("retrying", self.stderr)
        self.assertEqual(sum(c.startswith("cargo [nextest] [run]") for c in out), 2)

    def test_second_timeout_or_panic_fails(self):
        for failure in ("test timeout", "test failure"):
            out = self.commands(expected=1, GPU_FAIL="test timeout", RETRY_FAIL=failure)
            self.assertEqual(sum(c.startswith("cargo [nextest] [run]") for c in out), 3)

    def test_gpu_group_matches_the_holders_slot_budget(self):
        repo = Path(HERE).parent
        config = (repo / ".config/nextest.toml").read_text()
        holder = (repo / "crates/leo-lock/src/test_gpu.rs").read_text()
        slots = re.search(r"^const SLOTS: u64 = (\d+);$", holder, re.M)[1]
        self.assertIn("gpu = { max-threads = " + slots + " }", config)

    def test_only_the_gpu_profiles_leave_room_for_the_gate_wait(self):
        repo = Path(HERE).parent
        config = (repo / ".config/nextest.toml").read_text()
        holder = (repo / "crates/leo-lock/src/test_gpu.rs").read_text()
        bound = int(re.search(r"^pub const GATE_WAIT: Duration = Duration::from_secs\((\d+)\);$", holder, re.M)[1])
        found = [re.match(r"(.+?)\]\n(?:.*\n)*?slow-timeout = (.+)", s) for s in re.split(r"^\[", config, flags=re.M)]
        ceiling = '{ period = "%ds", terminate-after = 1, grace-period = "1s" }'
        gpu = ceiling % (5 + bound)
        self.assertEqual({m[1]: m[2] for m in found if m}, {
            "profile.default": ceiling % 5, "profile.check": gpu, "profile.check-retry": gpu,
            "profile.long": '{ period = "60s", terminate-after = 10 }'})
        report = (repo / "tools/nextest-report.py").read_text()
        self.assertRegex(report, r"(?m)^CEILING = 5 ")

    def test_runner_profiles_keep_timeout_evidence_and_measured_cpu_weights(self):
        config = (Path(HERE).parent / ".config/nextest.toml").read_text()
        self.assertIn("store-failure-output = true", config)
        self.assertIn("test-threads = 12", config)
        self.assertIn("filter = 'package(leo-lock) and test(/^(epoch_tests|segment_tests)::/)'\nthreads-required = 2", config)
        self.assertNotIn("binary_id(/^leo::", config)
        self.assertNotIn("binary_id(/^leo-lock::", config)

    def test_cpu_crates_match_the_gpu_group_exclusions(self):
        cpu = re.search(r"^cpu=\((.+)\)$", Path(CHECK_RUN).read_text(), re.M)[1].split()
        config = (Path(HERE).parent / ".config/nextest.toml").read_text()
        self.assertIn("filter = 'not package(/^(" + "|".join(cpu) + ")$/)'\ntest-group = \"gpu\"", config)


if __name__ == "__main__":
    unittest.main()
