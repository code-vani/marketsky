"""End-to-end test: runs the whole of run_all.py into a temporary folder (about 25 seconds)."""
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_all  # noqa: E402

SHIPPED = ROOT / "results"


def differences(a, b, path=""):
    """Paths at which two nested results differ. Numbers may differ by 0.001 (rounding)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in a.keys() | b.keys() for d in differences(a.get(k), b.get(k), f"{path}/{k}")]
    if isinstance(a, float) and isinstance(b, float):
        return [] if math.isclose(a, b, abs_tol=0.001) else [f"{path}: {a} != {b}"]
    return [] if a == b else [f"{path}: {a} != {b}"]


class RunAllTests(unittest.TestCase):
    def test_full_run_reproduces_the_shipped_results(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(run_all, "RES", Path(tmp)):
            with contextlib.redirect_stdout(io.StringIO()):
                run_all.main()
            made = {p.name for p in Path(tmp).iterdir()}
            fresh = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(made, {p.name for p in SHIPPED.iterdir()})
        shipped = json.loads((SHIPPED / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(differences(fresh, shipped), [])


if __name__ == "__main__":
    unittest.main()
