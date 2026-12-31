import unittest
import numpy as np
import pandas as pd
from final_shap import audit, regimes, explain_rows


class TestFrozenShap(unittest.TestCase):
    def setUp(self):
        idx = pd.date_range("2023-04-24", periods=2, freq="min")
        self.table = pd.DataFrame(0., index=idx, columns=[f"lag_{k}" for k in range(74,14,-1)])
        self.table["lag_15"] = -3.
        self.table["lag_74"] = 1.
        self.table["tree_bias"] = .5
        self.table["predicted_change"] = -1.5
        self.table["persistence"] = 100.
        self.table["forecast"] = 98.5
        self.table["origin"] = idx-pd.Timedelta(minutes=15)
        self.ref = self.table[["origin","persistence","forecast"]].rename(columns={"forecast":"xgboost"})

    def test_reconstruct(self):
        self.assertEqual(audit(self.table, self.ref, 15)["reconstruction"], 0.)

    def test_drift(self):
        for field in ("tree_bias","lag_74","persistence","forecast"):
            bad = self.table.copy()
            bad[field] += .1
            with self.subTest(field=field), self.assertRaises(AssertionError):
                audit(bad, self.ref, 15)

    def test_wrong_horizon(self):
        with self.assertRaises(ValueError):
            audit(self.table, self.ref, 60)
        with self.assertRaises(ValueError):
            explain_rows(None, self.table.iloc[:, :60], 5)

    def test_training_thresholds(self):
        labels, low, high = regimes(pd.Series(range(5)), pd.Series([1,2,3,10000]))
        self.assertEqual((low, high), (1.,3.))
        np.testing.assert_array_equal(labels, ["low","middle","high","high"])
