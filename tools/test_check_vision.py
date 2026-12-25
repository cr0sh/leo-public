#!/usr/bin/env python3
"""Tests of tools/check-vision.sh, the short vision regression gate: failure propagation, the refusal to run outside
the check lock, the timing summary, and the dispatch of vision tests. A temp copy of the scripts and locks, a temp state
dir, and a fake `cargo` and tools/gpu-test.sh: no Xcode, GPU, network or real cargo.
Run: python3 -m unittest discover -s tools -p 'test_*.py'"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
# what every passing gate runs through the focused GPU runner, in order (one leo-weights target in the fake build)
ALWAYS = ["gpu-test -p leo-weights --lib", "gpu-test -p leo-rank --test codec"]
REFUSED = 75

# fake cargo: logs its arguments; fails when FAKE_FAIL names its subcommand (fmt, clippy, test) and, for test, when the
# arguments contain FAKE_FAIL_ARGS; `test --no-run` prints the build manifest of one library test executable.
CARGO = r"""#!/bin/bash
[ "${LEO_TIMED_LOCK-}" = held ] || exit 10
echo "cargo $*" >>"$FAKE_LOG"
case "$1" in
  fmt|clippy|nextest) [ "${FAKE_FAIL-}" = "$1" ] && exit 3; exit 0;;
esac
if [[ " $* " == *" --no-run "* ]]; then
  [ "${FAKE_FAIL-}" = build ] && exit 4
  printf '%s\n' '{"reason":"build-script-executed"}'
  cat "$FAKE_BUILD_JSON"
  exit 0
fi
[ "${FAKE_FAIL-}" = test ] && exit 5
exit 0
"""
GPU_TEST = r"""#!/bin/bash
if [ -n "${CHECK_FLOCK-}" ]; then
    perl -MFcntl=:flock -e '
        open(my $check, ">>", "$ENV{XDG_STATE_HOME}/leo/check.lock") or die $!;
        open(my $timed, ">>", "$ENV{XDG_STATE_HOME}/leo/timed.lock") or die $!;
        die "lost check lock" if flock($check, LOCK_SH | LOCK_NB);
        die "inherited timed lock" if !flock($timed, LOCK_EX | LOCK_NB) || exists $ENV{LEO_TIMED_LOCK};
    ' || exit 11
fi
echo "gpu-test $*" >>"$FAKE_LOG"
[ "${FAKE_FAIL-}" = gpu ] && exit 6
[ "${FAKE_FAIL-}" = codec ] && [[ "$*" == *"--test codec"* ]] && exit 7
exit 0
"""
EXE = r"""#!/bin/bash
[ "${LEO_TIMED_LOCK-}" = held ] || exit 10
[ "$1" = --list ] || exit 9
echo "a::plain: test"
[ -z "$FAKE_TESTS" ] || echo "$FAKE_TESTS"
"""


def write(path: str, text: str, mode: int = 0o755) -> None:
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


class CheckVisionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.d = tempfile.mkdtemp(prefix="check-vision-")
        self.addCleanup(shutil.rmtree, self.d, True)
        self.tree = os.path.join(self.d, "tree")
        tools = os.path.join(self.tree, "tools")
        os.makedirs(tools)
        for n in ("check-vision.sh", "check-lock.pl", "timed-lock.pl"):
            shutil.copy(os.path.join(HERE, n), tools)
        write(os.path.join(tools, "gpu-test.sh"), GPU_TEST)
        self.state = os.path.join(self.d, "state")
        self.bin = os.path.join(self.d, "bin")
        os.makedirs(self.bin)
        write(os.path.join(self.bin, "cargo"), CARGO)
        self.log = os.path.join(self.d, "log")
        # the one fake test executable, of package leo-model
        pkgdir = os.path.join(self.d, "crates", "leo-model")
        os.makedirs(pkgdir)
        write(os.path.join(pkgdir, "Cargo.toml"), '[package]\nname = "leo-model"\nversion = "0.1.0"\n')
        exe = os.path.join(self.d, "model-tests")
        write(exe, EXE)
        self.build_json = os.path.join(self.d, "build.json")
        self.artifacts: list[str] = []
        self.add_target("leo-model", "lib", "leo_model", exe)
        self.add_target("leo-weights", "lib", "leo_weights", exe)

    def add_target(self, pkg: str, kind: str, name: str, exe: str | None = None) -> None:
        """A test executable of package `pkg` in the fake build output (listing: FAKE_TESTS, or its own LIST)."""
        pkgdir = os.path.join(self.d, "crates", pkg)
        os.makedirs(pkgdir, exist_ok=True)
        write(os.path.join(pkgdir, "Cargo.toml"), f'[package]\nname = "{pkg}"\nversion = "0.1.0"\n')
        if exe is None:
            exe = os.path.join(self.d, f"{pkg}-{name}")
            write(exe, EXE)
        self.artifacts.append(
            json.dumps(
                {
                    "reason": "compiler-artifact",
                    "manifest_path": os.path.join(pkgdir, "Cargo.toml"),
                    "target": {"name": name, "kind": [kind]},
                    "profile": {"test": True},
                    "executable": exe,
                }
            )
        )
        write(self.build_json, "\n".join(self.artifacts) + "\n", 0o644)

    def env(self, **extra: str) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("LEO_") and k not in ("CHECK_T0", "XDG_STATE_HOME")}
        env.update(
            PATH=self.bin + os.pathsep + os.environ["PATH"],
            XDG_STATE_HOME=self.state,
            FAKE_LOG=self.log,
            FAKE_BUILD_JSON=self.build_json,
            FAKE_TESTS="",
        )
        env.update(extra)
        return env

    def run_gate(self, *args: str, **extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", os.path.join(self.tree, "tools", "check-vision.sh"), *args],
            env=self.env(**extra),
            capture_output=True,
            text=True,
            timeout=60,
        )

    def calls(self) -> list[str]:
        if not os.path.exists(self.log):
            return []
        with open(self.log) as f:
            return f.read().splitlines()

    def test_success_prints_timing_and_runs_the_stages(self) -> None:
        r = self.run_gate()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("check-vision timing:", r.stderr)
        for stage in ("fmt:", "clippy:", "tests, vision-facing CPU crates:", "tests, leo-weights", "tests, leo-rank codec",
                      "vision tests, other"):
            self.assertIn(stage, r.stderr)
        self.assertIn("no vision tests found", r.stdout)
        c = self.calls()
        self.assertEqual(c[0], "cargo fmt --all --check")
        self.assertTrue(c[1].startswith("cargo clippy --workspace"), c)
        self.assertEqual(c[2], "cargo nextest run --workspace --locked -E package(/^(leo-engine|leo-server|leo-shm)$/)")
        self.assertEqual(c[3], "cargo test --doc --locked -p leo-engine -p leo-server -p leo-shm")
        # leo-weights and leo-rank's codec target run whole through the focused runner; nothing else does
        self.assertEqual([x for x in c if x.startswith("gpu-test")], ALWAYS)

    def test_focused_calls_keep_only_the_check_lock(self) -> None:
        self.add_target("leo-lock", "test", "vision_x")
        r = self.run_gate(CHECK_FLOCK="1", FAKE_TESTS="vision::a: test")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("gpu-test -p leo-model --lib -- --exact vision::a", self.calls())
        self.assertIn("cargo test --locked -p leo-lock --test vision_x", self.calls())

    def test_vision_tests_run_through_the_focused_gpu_runner(self) -> None:
        r = self.run_gate(FAKE_TESTS="vision::encoder::patches: test")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("gpu-test -p leo-model --lib -- --exact vision::encoder::patches", self.calls())

    def test_only_the_selected_cases_run_exactly(self) -> None:
        r = self.run_gate(FAKE_TESTS="vision::a: test\nvision::b: test\nx::revision_c: test")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("gpu-test -p leo-model --lib -- --exact vision::a vision::b", self.calls())
        self.assertFalse(any("revision_c" in x for x in self.calls()), self.calls())

    def test_a_vision_named_target_runs_whole(self) -> None:
        self.add_target("leo-rank", "test", "vision")
        self.add_target("leo-rank", "test", "revision")
        r = self.run_gate()
        self.assertEqual(r.returncode, 0, r.stderr)
        c = self.calls()
        self.assertIn("gpu-test -p leo-rank --test vision", c)
        self.assertFalse(any("--test revision" in x for x in c), c)

    def test_a_vision_named_target_of_a_cpu_crate_uses_plain_cargo(self) -> None:
        self.add_target("leo-lock", "test", "vision_x")
        r = self.run_gate()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("cargo test --locked -p leo-lock --test vision_x", self.calls())

    def test_leo_weights_targets_run_whole_and_a_missing_one_fails(self) -> None:
        self.add_target("leo-weights", "test", "shm")
        r = self.run_gate()
        self.assertEqual(r.returncode, 0, r.stderr)
        c = self.calls()
        self.assertIn("gpu-test -p leo-weights --lib", c)
        self.assertIn("gpu-test -p leo-weights --test shm", c)
        # no leo-weights target in the build output: fail closed
        self.artifacts = [a for a in self.artifacts if "leo-weights" not in a]
        write(self.build_json, "\n".join(self.artifacts) + "\n", 0o644)
        r = self.run_gate()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no leo-weights test target found", r.stderr)

    def test_a_failing_weights_test_fails_the_gate_before_vision_tests(self) -> None:
        self.add_target("leo-rank", "test", "vision")
        r = self.run_gate(FAKE_FAIL="gpu")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("tests, leo-weights (GPU runner; GPU lock waits included): ", r.stderr)
        self.assertIn("(exit 6)", r.stderr)
        self.assertEqual([x for x in self.calls() if x.startswith("gpu-test")], ["gpu-test -p leo-weights --lib"])

    def test_names_merely_containing_vision_do_not_count(self) -> None:
        r = self.run_gate(FAKE_TESTS="remote::tests::a_replaced_revision_keeps_it: test")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual([x for x in self.calls() if x.startswith("gpu-test")], ALWAYS)

    def test_failing_stage_fails_the_gate_and_stops_later_stages(self) -> None:
        for fail, later in (("fmt", "clippy"), ("clippy", "nextest"), ("nextest", "--doc"),
                            ("test", "--no-run"), ("build", "gpu-test")):
            with self.subTest(fail=fail):
                if os.path.exists(self.log):
                    os.remove(self.log)
                r = self.run_gate(FAKE_FAIL=fail, FAKE_TESTS="vision::x: test")
                self.assertNotEqual(r.returncode, 0, r.stderr)
                self.assertIn("check-vision timing:", r.stderr)
                self.assertIn("(exit ", r.stderr)
                self.assertFalse(any(later in x for x in self.calls() if not x.startswith("cargo " + fail)), self.calls())

    def test_a_failing_codec_test_fails_the_gate_before_vision_tests(self) -> None:
        r = self.run_gate(FAKE_FAIL="codec", FAKE_TESTS="vision::x: test")
        self.assertNotEqual(r.returncode, 0, r.stderr)
        self.assertIn("(exit 7)", r.stderr)
        self.assertEqual([x for x in self.calls() if x.startswith("gpu-test")], ALWAYS)

    def test_failing_gpu_test_fails_the_gate(self) -> None:
        r = self.run_gate(FAKE_FAIL="gpu", FAKE_TESTS="vision::x: test")
        self.assertNotEqual(r.returncode, 0, r.stderr)
        self.assertIn("(exit 6)", r.stderr)

    def test_inner_part_refuses_without_the_check_lock(self) -> None:
        r = self.run_gate("--inner")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not running under the single-flight check lock", r.stderr)
        self.assertEqual(self.calls(), [])

    def test_another_check_holding_the_lock_refuses_at_once(self) -> None:
        os.makedirs(os.path.join(self.state, "leo"))
        lock = os.path.join(self.state, "leo", "check.lock")
        holder = subprocess.Popen(["perl", os.path.join(self.tree, "tools", "check-lock.pl"), lock, "sleep", "30"], env=self.env())
        self.addCleanup(holder.wait)
        self.addCleanup(holder.terminate)
        end = 100
        while end and not (os.path.exists(lock) and os.path.getsize(lock)):
            subprocess.run(["sleep", "0.05"])
            end -= 1
        r = self.run_gate()
        self.assertEqual(r.returncode, REFUSED, r.stderr)
        self.assertEqual(self.calls(), [])

    def test_arguments_are_refused(self) -> None:
        self.assertEqual(self.run_gate("--help").returncode, 2)


if __name__ == "__main__":
    unittest.main()
