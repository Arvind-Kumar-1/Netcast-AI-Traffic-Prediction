import unittest
import pandas as pd
from report_final_efficiency import NEURAL, validate, summarize


class FinalEfficiencyTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame([
            dict(horizon=h, model=m, repeat=r, prep_s=3., forward_s=.6, batch_s=3.6,
                 calls=128, online_diff=0., batch_diff=0., p50_ms=.3, p95_ms=.5,
                 mean_ms=.36, train_s=36.)
            for h in (5, 15, 60) for m in NEURAL for r in range(41,46)])

    def test_scenario(self):
        validate(self.rows, True)
        row = summarize(self.rows, 100).iloc[0]
        self.assertAlmostEqual(row.online_1000_scenario_wh, .01)
        self.assertAlmostEqual(row.batch_scenario_wh, .1)
        self.assertAlmostEqual(row.train_scenario_wh, 1.)

    def test_duplicate(self):
        self.rows.loc[0, "repeat"] = 42
        with self.assertRaises(ValueError):
            validate(self.rows, True)

    def test_invalid_measurements(self):
        for col, value in [("online_diff", .006), ("batch_diff", float("nan")),
                           ("batch_s", .6), ("p95_ms", .1), ("calls", 127)]:
            rows = self.rows.copy()
            rows.loc[0, col] = value
            with self.subTest(col=col), self.assertRaises(ValueError):
                validate(rows, True)
