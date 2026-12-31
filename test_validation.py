import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(".packages").resolve()))
import numpy as np
import pandas as pd
from validate_horizons import partitions,bootstrap
from audit_vmd import matched_rmse


class ValidationChecks(unittest.TestCase):
    def test_forecast_origin_boundaries(self):
        y=pd.Series(np.arange(2000.),index=pd.date_range("2023",periods=2000,freq="min"))
        for h in [5,15,60]:
            train,val=partitions(y,h)
            self.assertLessEqual(train.index[-1],val.index[0]-pd.Timedelta(minutes=h))
            self.assertEqual(val.iloc[0,-2],1400-h)
            self.assertEqual(val.iloc[0,0],1400-h-59)
            altered=y.copy()
            altered.iloc[1400-h+1:]=999999.
            new_train,new_val=partitions(altered,h)
            pd.testing.assert_frame_equal(train,new_train)
            pd.testing.assert_series_equal(val.iloc[0,:-1],new_val.iloc[0,:-1])

    def test_block_units_and_pairing(self):
        for b in [1,17,100]:
            np.testing.assert_allclose(bootstrap(np.full(100,-5.),b,100),[-5,-5])
        with self.assertRaises(ValueError):
            bootstrap(np.array([np.nan]),1)

    def test_mode_permutation(self):
        a=np.random.default_rng(41).normal(size=(60,3))
        self.assertEqual(matched_rmse(a,a[:,[2,0,1]]),0.)
