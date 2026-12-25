"""The cold-prefill baseline's client, page helper and time budget: each tool's own self-test (scratch files, no server)."""
from pathlib import Path
import subprocess
import sys
import unittest


class SelfTests(unittest.TestCase):
    def check(self, tool):
        r = subprocess.run([sys.executable, str(Path(__file__).with_name(tool)), "--self-test"], capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout), (0, "self-test ok\n"), r.stderr)

    def test_prefill_profile(self):
        self.check("prefill-profile.py")

    def test_engram_pages(self):
        self.check("engram-pages.py")

    def test_prefill_budget(self):
        self.check("prefill-budget.py")


if __name__ == "__main__":
    unittest.main()
