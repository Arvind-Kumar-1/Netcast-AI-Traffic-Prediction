import unittest
import numpy as np
import pandas as pd
from phase2 import integrate, summarize


class ModelTests(unittest.TestCase):
    def test_arima_no_drift(self):
        y = np.ones((2, 60))*10
        np.testing.assert_allclose(integrate(y, np.ones(5)), [10, 10])

    def test_recursive_differences(self):
        y = np.array([[10., 12., 16.]])
        # Predicted increments are 2.5 then 2.25.
        self.assertAlmostEqual(integrate(y, np.array([.5, .25]), 2)[0], 20.75)

    def test_seed_errors_are_averaged_after_scoring(self):
        df = pd.DataFrame(dict(actual=[5.], origin=[0], gru_1=[4.], gru_2=[6.]))
        _, summary = summarize(df)
        self.assertEqual(summary.loc["gru", "mae"], 1)
