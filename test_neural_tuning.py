import unittest
import numpy as np
import pandas as pd
import torch
from tune_neural import inner_split,fit


class TuningChecks(unittest.TestCase):
    def test_boundary_labels_available_at_origin(self):
        rows=pd.DataFrame(index=pd.date_range("2023",periods=1000,freq="min"))
        fitting,tuning=inner_split(rows)
        self.assertEqual(rows.index[fitting][-1],rows.index[tuning][0]-pd.Timedelta(minutes=15))
        self.assertFalse((fitting&tuning).any())
        self.assertEqual(fitting.sum(),786)

    def test_scaling_uses_only_given_fitting_rows(self):
        torch.set_num_threads(2)
        x=torch.arange(60,dtype=torch.float32).repeat(8,1)
        rows=pd.DataFrame(x.numpy(),columns=[f"lag_{i}" for i in range(74,14,-1)])
        rows["target"]=60.
        _,state=fit(x,rows,"gru",.001,41)
        self.assertAlmostEqual(state["mean"].item(),29.5)
        np.testing.assert_allclose(state["scale"].item(),rows.iloc[:,:-1].values.std(ddof=1),rtol=1e-6)

    def test_fit_supports_sixty_minute_lags(self):
        x=torch.arange(60,dtype=torch.float32).repeat(8,1)
        rows=pd.DataFrame(x.numpy(),columns=[f"lag_{i}" for i in range(119,59,-1)])
        rows["target"]=60.
        model,state=fit(x,rows,"gru",.005,41)
        from tune_neural import forecast
        prediction=forecast(model,state,x,rows)
        self.assertEqual(prediction.shape,(8,))
        self.assertTrue(np.isfinite(prediction).all())
