"""Compare forecasting methods on the authors' preprocessed hourly Milan series."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baseline import scores
from recurrent import SEEDS
from tune_neural import features, fit, forecast
from validate_horizons import fit_xgb, xgb

RAW = Path("datasets/raw/milan")
OUT = Path("experiments/milan")
SOURCE = "https://raw.githubusercontent.com/Ferreira-O-Gabriel/Network-Traffic-Prediction/main/"
HASHES = {
    950: "832B4B8BE69FCB0874E5B1C576E69DD0F83E865D94CF48861065D92379C18578",
    951: "B9D70EC19387F3BE2F8647477F1DEFB3F9BF19CE56CBEE8E40F8F978F48C25C5",
    952: "B9D70EC19387F3BE2F8647477F1DEFB3F9BF19CE56CBEE8E40F8F978F48C25C5",
}


def load(cell):
    path = RAW / f"CellID{cell}.csv"
    if not path.exists():
        import requests
        response = requests.get(SOURCE + path.name, timeout=30)
        response.raise_for_status()
        payload = response.content
    else:
        payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest().upper() != HASHES[cell]:
        raise ValueError(f"Unexpected source file hash for cell {cell}")
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    values = np.loadtxt(path)
    if values.shape != (62 * 24,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected 62 days of nonnegative hourly activity")
    return pd.Series(values)


def main():
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    runs = []
    for cell in [950, 951]:
        activity = load(cell).iloc[:55 * 24]
        # Relative hourly timestamps support the existing chronological tuning helper.
        activity.index = pd.date_range("2000-01-01", periods=len(activity), freq="h")
        for horizon in [1, 6]:
            rows = pd.DataFrame({
                f"lag_{lag}": activity.shift(lag)
                for lag in range(horizon + 59, horizon - 1, -1)
            }).assign(target=activity).dropna()
            cutoff = activity.index[50 * 24]
            train = rows.loc[:cutoff - pd.Timedelta(hours=horizon)]
            val = rows.loc[cutoff:]
            frame = pd.DataFrame(index=val.index)
            frame["actual"] = val.target
            frame["persistence"] = activity.shift(horizon)
            frame["daily"] = activity.shift(24)
            frame["weekly"] = activity.shift(168)
            x = train.iloc[:, :-1]
            mean, scale = x.mean(), x.std().replace(0, 1)
            normalized = ((x - mean) / scale).values
            center = train.target.mean()
            weights = np.linalg.solve(normalized.T @ normalized + np.eye(60),
                                      normalized.T @ (train.target.values - center))
            frame["ridge"] = ((val.iloc[:, :-1] - mean) / scale) @ weights + center
            # Fixed CESNET-selected settings, with weights fitted on Milan.
            booster = fit_xgb(train, {"depth": 5, "rounds": 240})
            frame["xgboost"] = booster.predict(xgb.DMatrix(val.iloc[:, :-1])) + val.iloc[:, -2]
            for method in ["raw", "haar", "vmd"]:
                fitting, validation = features(train, method), features(val, method)
                for kind in ["lstm", "gru"]:
                    for seed in SEEDS:
                        model, state = fit(fitting, train, kind, .005, seed)
                        frame[f"{method}_{kind}_{seed}"] = forecast(model, state, validation, val)
            if len(frame) != 120 or not np.isfinite(frame.values).all():
                raise ValueError("Incomplete validation forecasts")
            for name in frame.columns.drop("actual"):
                model, separator, seed = name.rpartition("_")
                runs.append(dict(cell=cell, horizon_hours=horizon,
                                 model=model if separator else name,
                                 seed=int(seed) if separator else None, n=len(frame),
                                 **scores(frame.actual.values, frame[name].values)))
            frame.index = np.arange(50 * 24, 55 * 24)
            frame.to_csv(OUT / f"cell{cell}_{horizon}h.csv", index_label="sample_index")
    records = pd.DataFrame(runs)
    records.to_csv(OUT / "runs.csv", index=False)
    summary = records.groupby(["cell", "horizon_hours", "model"])[["mae", "rmse", "smape_pct"]].mean()
    summary.to_csv(OUT / "metrics.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
