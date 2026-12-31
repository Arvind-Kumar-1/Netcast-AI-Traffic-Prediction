import unittest
import numpy as np
import pandas as pd
from decomposition import transform
from explore import windows


class DecompositionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(4).normal(100, 8, (3, 60))

    def test_haar_reconstruction(self):
        bands = transform(self.x, "haar")
        np.testing.assert_allclose(bands.sum(-1), self.x)
        np.testing.assert_allclose((bands**2).sum(), (self.x**2).sum())
        np.testing.assert_allclose(bands[:, :, 1:].mean(axis=1), 0, atol=1e-12)

    def test_constant_and_zero(self):
        x = np.array([[0.]*60, [35.]*60])
        for method in ("vmd", "haar"):
            bands = transform(x, method)
            np.testing.assert_allclose(bands[:, :, 0], x, atol=1e-9)
            np.testing.assert_allclose(bands[:, :, 1:], 0, atol=1e-9)

    def test_forecast_origin_isolation(self):
        y = pd.Series(np.arange(100.), index=pd.date_range("2023", periods=100, freq="min"))
        before = windows(y).iloc[:, :-1].values
        y.iloc[60:] = 10000
        after = windows(y).iloc[:, :-1].values
        for method in ("haar", "vmd"):
            np.testing.assert_allclose(transform(before[:1], method)[0], transform(after, method)[0])

    def test_vmd_spectral_order(self):
        t = np.arange(60)+.5
        x = 50 + np.cos(2*np.pi*t/6) + np.cos(2*np.pi*t/3)
        bands = transform(x[None], "vmd")[0]
        peaks = abs(np.fft.rfft(bands, axis=0)).argmax(axis=0)
        np.testing.assert_array_equal(peaks, [0, 10, 20])
        np.testing.assert_allclose(bands.sum(-1), x, atol=1e-8)

    def test_reject_invalid_windows(self):
        for x in [np.ones((1, 59)), np.full((1, 60), np.nan)]:
            with self.assertRaises(ValueError):
                transform(x, "vmd")
