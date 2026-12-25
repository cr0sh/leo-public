"""The routine GPU stage moves executables, not Cargo targets or test selection."""
import copy
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest


stage = runpy.run_path(str(Path(__file__).with_name("check-stage.py")))["stage"]


class StageTest(unittest.TestCase):
    def test_pins_require_residency_and_bind_the_pre_listing_build(self):
        script = Path(__file__).with_name("check-stage.py").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            ws = work / "ws"
            debug = ws / "target/debug"
            store = ws / "target/nextest/check"
            (debug / "examples").mkdir(parents=True)
            store.mkdir(parents=True)
            subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
            ctl = work / "leoctl"
            ctl.write_text("#!/bin/sh\n[ \"$*\" = '--json segment' ] || exit 2\necho \"$SEGMENT\"\n")
            ctl.chmod(0o755)

            def pin(state):
                env = dict(os.environ, PATH=str(work) + ":" + os.environ["PATH"],
                           SEGMENT=json.dumps({"event": "segment", "state": state}))
                return subprocess.run(["python3", script, "--pin-tree", work], env=env, cwd=ws,
                                      capture_output=True, text=True)

            missing = pin("none")
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("not resident", missing.stdout)
            self.assertFalse((work / "tree.json").exists())
            pin("resident").check_returncode()
            for name in ("leo-check", "leo-model", "examples/warm-test-gpu", "examples/prepare-test-fixtures"):
                (debug / name).write_text(name)
            bins = {"rust-binaries": {"leo-model": {"binary-path": str(debug / "leo-model")}}}
            (store / "bins.json").write_text(json.dumps(bins))
            (store / "cargo.json").write_text("{}")
            subprocess.run(["python3", script, "--pin-build", work, store], cwd=ws, check=True)
            hashes = json.loads((work / "build.json").read_text())
            self.assertEqual(hashes["leo-model"], hashlib.sha256(b"leo-model").hexdigest())
            self.assertEqual(hashes["warm-test-gpu"], hashlib.sha256(b"examples/warm-test-gpu").hexdigest())
            (debug / "leo-check").write_text("different")
            self.assertEqual((work / "leo-check").read_text(), "leo-check")
            runner = work / "cargo-nextest"
            self.assertEqual(subprocess.check_output(["/usr/bin/lipo", "-archs", runner]).split(), [b"arm64"])
            self.assertTrue(os.access(runner, os.X_OK))
            self.assertEqual(hashes["cargo-nextest"], hashlib.sha256(runner.read_bytes()).hexdigest())

    def test_interrupted_staging_cleanup_does_not_follow_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "check-bin"
            abandoned = directory / "tmp4n9x2_ab"
            abandoned.mkdir(parents=True)
            (abandoned / "test-gpu").write_text("leftover")
            link = directory / "tmpabcdefgh"
            link.symlink_to(root, target_is_directory=True)
            warmup = root / "warmup"
            warmup.write_text("warm")
            stage({"rust-binaries": {}}, directory, warmup, set())
            self.assertFalse(abandoned.exists())
            self.assertTrue(warmup.exists())

    def test_only_gpu_paths_change_and_stale_binaries_are_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "check-bin"
            warmup = root / "warmup"
            warmup.write_text("warm")
            for run in ["first", "second"]:
                binary = root / run
                binary.write_text(f"#!/bin/sh\necho {run}\n")
                binary.chmod(0o755)
                source = {"rust-build-meta": {"non-test-binaries": {"leo": "target/debug/leo"}},
                          "rust-binaries": {"leo::cpu": {"binary-path": "target/missing"},
                                            "new::bin/x": {"binary-path": str(binary), "kind": "bin"}}}
                metadata = copy.deepcopy(source)
                stage(metadata, directory, warmup, {"leo"})
                dest = Path(metadata["rust-binaries"]["new::bin/x"]["binary-path"])
                self.assertEqual(dest.parent, directory)
                self.assertEqual((dest.parent / "warm-test-gpu").read_text(), "warm")
                self.assertTrue(os.access(dest, os.X_OK))
                self.assertEqual(subprocess.check_output([dest], text=True).strip(), run)
                self.assertFalse(binary.samefile(dest))
                source["rust-binaries"]["new::bin/x"]["binary-path"] = str(dest)
                self.assertEqual(metadata, source)
                self.assertEqual(len(list(directory.iterdir())), 2)
