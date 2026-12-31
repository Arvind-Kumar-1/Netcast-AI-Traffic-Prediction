import unittest
import pandas as pd
from efficiency_report import summarize


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        names = "ridge arima xgboost lstm gru haar_lstm haar_gru vmd_lstm vmd_gru"
        self.rows = pd.DataFrame([dict(model=n, seed=s, train_s=36., batch_s=3.6,
            mean_ms=.36, parameters=1, mae=1., replay_max_diff_mbps=0.)
            for n in names.split() for s in range(41, 44)])

    def test_constant_power_units(self):
        r = summarize(self.rows, 100).iloc[0]
        self.assertAlmostEqual(r.train_scenario_wh, 1)
        self.assertAlmostEqual(r.batch_scenario_wh, .1)
        self.assertAlmostEqual(r.online_1000_scenario_wh, .01)

    def test_missing_run(self):
        with self.assertRaises(ValueError):
            summarize(self.rows.iloc[:-1], 100)

    def test_forecast_drift(self):
        self.rows.loc[0, "replay_max_diff_mbps"] = 1
        with self.assertRaises(ValueError):
            summarize(self.rows, 100)
