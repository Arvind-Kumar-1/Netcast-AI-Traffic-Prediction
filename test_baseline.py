import unittest
import pandas as pd
import numpy as np
from baseline import forecasts, scores


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.y = pd.Series(np.arange(2000, dtype=float),
                           index=pd.date_range("2023-01-01", periods=2000, freq="min"))

    def test_future_changes_do_not_affect_forecast(self):
        self.y.iloc[1985:] = 99999
        row = forecasts(self.y).iloc[-1]
        self.assertEqual(row.persistence, 1984)
        self.assertEqual(row.daily, 559)
        self.assertEqual(row.origin, self.y.index[1984])

    def test_gap(self):
        with self.assertRaises(ValueError):
            forecasts(self.y.drop(self.y.index[10]))

    def test_horizon(self):
        for h in [0, 1441]:
            with self.assertRaises(ValueError):
                forecasts(self.y, h)

    def test_zero_and_nonzero(self):
        result = scores(np.array([0., 2.]), np.array([0., 0.]))
        self.assertEqual(result["smape_pct"], 100)
        self.assertEqual(result["mae"], 1)
        self.assertAlmostEqual(result["rmse"], 2**0.5)
