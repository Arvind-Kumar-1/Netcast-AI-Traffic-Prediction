"""Reusable local TreeSHAP explanation for the saved XGBoost forecast."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(".packages").resolve()))
import numpy as np
import xgboost as xgb
from phase3 import BASE


def explain(history):
    x=np.asarray(history,dtype=float)
    if x.shape!=(60,) or not np.isfinite(x).all() or (x<0).any():
        raise ValueError("Expected 60 finite nonnegative Mbps readings, oldest first")
    booster=xgb.Booster(params={"nthread":3})
    booster.load_model(BASE/"xgboost.json")
    dm=xgb.DMatrix(x[None],feature_names=[f"lag_{i}" for i in range(74,14,-1)])
    phi=booster.predict(dm,pred_contribs=True,approx_contribs=False)[0]
    change=float(booster.predict(dm)[0])
    np.testing.assert_allclose(phi.sum(),change,atol=.02,rtol=1e-5)
    return dict(persistence_mbps=float(x[-1]), tree_bias_mbps=float(phi[-1]),
        predicted_change_mbps=change, forecast_mbps=float(x[-1]+change),
        contributions_mbps={f"lag_{i}":float(v) for i,v in zip(range(74,14,-1),phi[:-1])})
