"""Replay saved forecasts using a single 60-minute history in Mbps."""
import numpy as np
import pandas as pd
import torch
from phase2 import integrate, OUT, SEEDS
from recurrent import Predictor


def predict(history):
    import xgboost as xgb
    x = np.asarray(history, dtype=float)
    if x.shape != (60,) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected 60 consecutive nonnegative Mbps readings")
    result = {"arima": integrate(x[None], np.load(OUT/"arima.npy"))[0]}
    model = xgb.Booster(params={"nthread": 2})
    model.load_model(OUT/"xgboost.json")
    row = pd.DataFrame([x], columns=[f"lag_{k}" for k in range(74, 14, -1)])
    result["xgboost"] = x[-1] + model.predict(xgb.DMatrix(row))[0]
    v = torch.tensor(x[None], dtype=torch.float32)
    with torch.no_grad():
        for kind in ["lstm", "gru"]:
            for seed in SEEDS:
                key = f"{kind}_{seed}"
                checkpoint = torch.load(OUT/f"{key}.pt", weights_only=True)
                net = Predictor(kind)
                net.load_state_dict(checkpoint["weights"])
                net.eval()
                std = checkpoint["std"]
                delta = net((v-checkpoint["mean"])/std)
                result[key] = (v[:, -1]+std*delta).item()
    return pd.Series(result)


if __name__ == "__main__":
    from baseline import cesnet
    torch.set_num_threads(2)
    row = pd.read_csv(OUT/"validation.csv", nrows=1).iloc[0]
    history = cesnet().loc[:row.origin].tail(60)
    values = predict(history)
    np.testing.assert_allclose(values, row[values.index].astype(float), atol=.005, rtol=0)
    print("First validation forecast verified for all saved models", values, sep="\n")
