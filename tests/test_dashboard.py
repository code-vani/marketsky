"""The dashboard must show the same numbers as the backtest results."""
import sys
import unittest
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import make_dashboard  # noqa: E402


class DashboardTests(unittest.TestCase):
    def test_numbers_match_the_results(self):
        d = make_dashboard.collect()
        perf = d["perf"]["all 2012-2026"]
        self.assertAlmostEqual(prod(1 + r for r in d["ret"]) - 1, perf["total_return"], places=3)
        self.assertEqual(len(d["trades"]), perf["closed_trades"])
        self.assertAlmostEqual(sum(t[3] > 0 for t in d["trades"]) / len(d["trades"]), perf["win_rate"], places=4)
        self.assertEqual(sum(r >= 0.01 for _, r in d["months"]), perf["months_target_hit"])
        self.assertEqual({len(d[k]) for k in ("date", "spy", "votes", "raw", "pos", "ret", "bhret")}, {len(d["date"])})


if __name__ == "__main__":
    unittest.main()
