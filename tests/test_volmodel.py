"""Unit tests. Run with:  python -m unittest discover -s tests"""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from volmodel import data, evaluation, models

ROOT = Path(__file__).resolve().parents[1]


class TestReturns(unittest.TestCase):
    def setUp(self):
        idx = pd.DatetimeIndex(
            ["2025-03-03 09:30", "2025-03-03 10:30", "2025-03-03 15:30",
             "2025-03-04 09:30", "2025-03-04 10:30", "2025-03-04 15:30"],
            tz=data.TZ)
        h = pd.DataFrame({"Open": [100, 101, 102, 104, 103, 102],
                          "Close": [101, 102, 103, 103, 102, 105]}, index=idx, dtype=float)
        h["date"] = h.index.tz_localize(None).normalize()
        h["slot"] = h.index.strftime("%H:%M")
        self.h = h

    def test_overnight_plus_intraday_is_close_to_close(self):
        bars, on = data.hourly_returns(self.h)
        rz = data.daily_realized(bars, on)
        expected = 100 * np.log(105 / 103)
        self.assertAlmostEqual(rz["r_cc"].iloc[0], expected, places=12)
        self.assertAlmostEqual(on.iloc[0], 100 * np.log(104 / 103), places=12)

    def test_first_bar_intraday_is_open_to_close(self):
        bars, _ = data.hourly_returns(self.h)
        first = bars[bars["first"]]
        self.assertAlmostEqual(first["intra"].iloc[0], 100 * np.log(103 / 104), places=12)

    def test_diurnal_factor_normalised(self):
        bars, _ = data.hourly_returns(self.h)
        s = data.diurnal_factor(bars)
        self.assertAlmostEqual(float((s.reindex(bars["slot"]).values ** 2).mean()), 1.0)


class TestEstimationGuards(unittest.TestCase):
    def test_decimal_returns_are_rejected(self):
        rng = np.random.default_rng(0)
        y = pd.Series(rng.standard_normal(1000) * 0.005)
        with self.assertRaises(models.EstimationError):
            models.fit(y, "GARCH-N")

    def test_recovers_known_parameters(self):
        rng = np.random.default_rng(1)
        n, omega, alpha, beta = 6000, 0.05, 0.08, 0.90
        h, y = omega / (1 - alpha - beta), np.empty(n)
        for t in range(n):
            y[t] = np.sqrt(h) * rng.standard_normal()
            h = omega + alpha * y[t] ** 2 + beta * h
        res = models.fit(pd.Series(y), "GARCH-N")
        self.assertAlmostEqual(res.params["alpha[1]"], alpha, delta=0.03)
        self.assertAlmostEqual(res.params["beta[1]"], beta, delta=0.04)


class TestEvaluation(unittest.TestCase):
    def test_kupiec_known_value(self):
        hits = np.zeros(250, dtype=int)
        hits[:5] = 1  # 5 violations in 250 days at the 1% level
        lr, p = evaluation.kupiec(hits, 0.01)
        self.assertAlmostEqual(lr, 1.9568, places=3)
        self.assertAlmostEqual(p, 0.1619, places=3)

    def test_kupiec_zero_hits_finite(self):
        lr, p = evaluation.kupiec(np.zeros(100, dtype=int), 0.01)
        self.assertTrue(np.isfinite(lr) and 0 < p <= 1)

    def test_christoffersen_detects_clustering(self):
        clustered = np.zeros(500, dtype=int)
        clustered[100:110] = 1
        spread = np.zeros(500, dtype=int)
        spread[::50] = 1
        self.assertLess(evaluation.christoffersen(clustered, 0.02)["p_ind"], 0.01)
        self.assertGreater(evaluation.christoffersen(spread, 0.02)["p_ind"], 0.1)

    def test_qlike_minimised_at_truth(self):
        self.assertEqual(evaluation.qlike(np.array([2.0]), np.array([2.0]))[0], 0.0)
        self.assertGreater(evaluation.qlike(np.array([2.0]), np.array([1.0]))[0], 0)

    def test_dm_sign(self):
        rng = np.random.default_rng(2)
        bench = rng.uniform(1, 2, 300)
        better = bench - 0.5 + 0.1 * rng.standard_normal(300)
        dm = evaluation.diebold_mariano(bench, better)
        self.assertGreater(dm["stat"], 0)
        self.assertLess(dm["p"], 0.01)
        self.assertTrue(np.isnan(evaluation.diebold_mariano(bench, bench - 0.5)["stat"]))


@unittest.skipUnless((ROOT / "data" / "wmt_hourly.csv").exists(), "data not present")
class TestSavedData(unittest.TestCase):
    def test_hourly_sample(self):
        h = data.load_hourly(ROOT / "data" / "wmt_hourly.csv")
        bars, on = data.hourly_returns(h)
        self.assertEqual(len(bars), 1744)
        self.assertEqual(len(on), 250)
        self.assertEqual(set(bars["slot"]), {f"{k:02d}:30" for k in range(9, 16)})


if __name__ == "__main__":
    unittest.main()
