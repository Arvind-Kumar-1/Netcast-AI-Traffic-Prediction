import unittest
import numpy as np
import pandas as pd
from baseline import boundaries
from evaluate_cesnet import HORIZONS, test_rows


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.y = pd.Series(np.arange(3000.), index=pd.date_range("2023-01-01", periods=3000, freq="min"))
        self.stop = boundaries(len(self.y))[1]

    def test_future_does_not_change_inputs(self):
        for h in HORIZONS:
            rows, frame = test_rows(self.y, h)
            self.assertTrue(rows.index.equals(self.y.index[self.stop:]))
            origin = self.stop-h
            np.testing.assert_array_equal(rows.iloc[0, :-1], self.y.iloc[origin-59:origin+1])
            changed = self.y.copy()
            changed.iloc[origin+1:] += 100
            other, baseline = test_rows(changed, h)
            np.testing.assert_array_equal(rows.iloc[0, :-1], other.iloc[0, :-1])
            pd.testing.assert_series_equal(frame.iloc[0, 1:], baseline.iloc[0, 1:])
            self.assertNotEqual(rows.target.iloc[0], other.target.iloc[0])

    def test_common_exclusions(self):
        for offset in [0, -1440, -15, -74]:
            y = self.y.copy()
            y.iloc[self.stop+offset] = np.nan
            rows, frame = test_rows(y, 15)
            self.assertTrue(rows.index.equals(frame.index))
            self.assertNotIn(y.index[self.stop], frame.index)
            self.assertIn(y.index[-1], frame.index)
