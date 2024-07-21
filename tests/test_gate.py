"""The gate's self-test, wired into pytest as well as `python3 scripts/gate.py --selftest`.

There is nothing here beyond the self-test: the fixtures live inside scripts/gate.py so a
checker and its proof that it can fail stay in one file. This wrapper exists so `pytest`
(or `python3 -m unittest`) finds a test at all.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class GateSelfTest(unittest.TestCase):
    def test_gate_selftest_passes(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "gate.py"), "--selftest"],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
