import unittest
import numpy as np
import pandas as pd
from pathlib import Path
from report_phase5 import aggregate


class ExplanationChecks(unittest.TestCase):
    def test_signed_ablation_summary(self):
        rows=pd.DataFrame([dict(experiment="frozen",method="haar",network="gru",
            component="A2",seed=s,delta_mae=d,mae=10+d) for s,d in [(41,-2),(42,4)]])
        result=aggregate(rows).iloc[0]
        self.assertEqual(result.delta_mae,1)
        self.assertEqual(result.positive_seeds,1)

    @unittest.skipUnless(Path("experiments/cesnet/explainability_15min/shap_values.csv").exists(),
                         "Run phase5.py to create explanation outputs")
    def test_full_forecast_shap_additivity(self):
        table=pd.read_csv("experiments/cesnet/explainability_15min/shap_values.csv",index_col=0)
        contributions=table.drop(columns=["forecast","persistence"]).sum(axis=1)
        np.testing.assert_allclose(contributions+table.persistence,table.forecast,atol=.02,rtol=1e-5)
