"""benchmark_suite._summary saf bir toplayıcıdır; canlı backend olmadan test edilebilir."""
import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tests import benchmark_suite as bs


class TestSummaryDescentCoverage(unittest.TestCase):
    def _r(self, ran, f1=0.5):
        return {"passed": True, "latency": 1.0, "routing_hit": None, "has_gold": True,
                "score": {"em": 0.0, "f1": f1, "contains": 1.0}, "descent_ran": ran}

    def test_coverage_percent(self):
        s = bs._summary([self._r(True), self._r(True), self._r(False), self._r(False)])
        self.assertEqual(s["descent_cov"], 50.0)

    def test_missing_flag_counts_as_not_ran(self):
        r = self._r(True); r.pop("descent_ran")
        s = bs._summary([r, self._r(True)])
        self.assertEqual(s["descent_cov"], 50.0)

    def test_empty(self):
        self.assertEqual(bs._summary([])["descent_cov"], 0.0)


if __name__ == "__main__":
    unittest.main()
