"""Check the exported predictions independently of model inference."""
import numpy as np
import pandas as pd
from pathlib import Path
from baseline import cesnet, boundaries

root = Path("experiments/cesnet/final_test")
y = cesnet()
runs = pd.read_csv(root/"runs.csv")
assert len(runs) == 102
for h in (5, 15, 60):
    f = pd.read_csv(root/f"test_{h}min.csv", parse_dates=["target_time","origin"], index_col=0)
    assert f.index.equals(y.index[boundaries(len(y))[1]:])
    assert (f.index-f.origin == pd.Timedelta(minutes=h)).all()
    for col, lag in [("actual",0), ("daily",1440), ("persistence",h)]:
        np.testing.assert_allclose(f[col], y.shift(lag).loc[f.index])
    subset = runs[runs.horizon == h]
    assert len(subset) == subset.run.nunique() == 34
    for r in subset.itertuples():
        p = f[r.run]
        e = f.actual-p
        smape = (200*e.abs()/(p.abs()+f.actual.abs())).fillna(0)
        np.testing.assert_allclose([e.abs().mean(), (e.pow(2).mean())**.5, smape.mean()],
                                   [r.mae, r.rmse, r.smape_pct], rtol=1e-10)
    print(h, "verified", len(f), "targets")
