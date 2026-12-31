import unittest
import numpy as np
import pandas as pd
from explore import gaps, windows
from compare import compare
from baseline import boundaries


class PreparationTests(unittest.TestCase):
    def test_alignment_and_missing_inputs(self):
        y = pd.Series(np.arange(100.), index=pd.date_range("2023", periods=100, freq="min"))
        self.assertEqual(windows(y).iloc[0].tolist(), list(range(60)) + [74])
        y.iloc[1:3] = np.nan
        self.assertEqual(gaps(y).minutes.tolist(), [2])
        self.assertEqual(windows(y).iloc[0].target, 77)

    def test_future_isolation(self):
        y = pd.Series(np.arange(16000.), index=pd.date_range("2023", periods=16000, freq="min"))
        cut, stop = boundaries(len(y))
        result = compare(y)
        self.assertEqual(len(result), stop-cut)
        self.assertEqual(result.weekly.iloc[0], cut-10080)
        y.iloc[cut-14:] = 1e6
        pd.testing.assert_frame_equal(result.iloc[:1].drop(columns="actual"),
                                      compare(y).iloc[:1].drop(columns="actual"))
        y.iloc[cut-14:cut] = np.arange(cut-14, cut)
        pd.testing.assert_frame_equal(result.iloc[:15].drop(columns="actual"),
                                      compare(y).iloc[:15].drop(columns="actual"))
