"""Validate saved checkpoints and compare individual runs on identical timestamps."""
import numpy as np
import pandas as pd
import torch
from phase3 import OUT, BASE, SEEDS, Predictor, infer, prepare
from baseline import scores, cesnet
from compare import split_windows
from decomposition import transform


def reload_model(key):
    state = torch.load(OUT/f"{key}.pt", map_location="cpu", weights_only=True)
    if key != f"{state['method']}_{state['kind']}_{state['seed']}":
        raise ValueError("Checkpoint metadata mismatch")
    model = Predictor(state["kind"], 3)
    model.load_state_dict(state["weights"])
    return model, state


def predict(history, method, kind, seed):
    """Forecast one target in Mbps from 60 consecutive observations."""
    if method not in ("haar", "vmd") or kind not in ("lstm", "gru") or seed not in SEEDS:
        raise ValueError("Unknown model")
    x = np.asarray(history, dtype=float)
    if x.shape != (60,) or np.any(x < 0):
        raise ValueError("Expected 60 nonnegative readings")
    model, state = reload_model(f"{method}_{kind}_{seed}")
    bands = torch.tensor(transform(x[None], method), dtype=torch.float32)
    v = (bands-state["mean"])/state["std"]
    return infer(model, v, torch.tensor([x[-1]], dtype=torch.float32), state["scale"]).item()


def evaluate():
    torch.set_num_threads(3)
    _, val = split_windows(cesnet())
    frame = pd.read_csv(BASE/"validation.csv", parse_dates=[0], index_col=0)
    pd.testing.assert_series_equal(val.target, frame.actual, check_names=False)
    if not (pd.to_datetime(frame.origin) == frame.index-pd.Timedelta(minutes=15)).all():
        raise ValueError("Incorrect forecast origins")
    last = torch.tensor(val.lag_15.values, dtype=torch.float32)
    diagnostics, runs = [], []
    for method in ["raw", "haar", "vmd"]:
        if method != "raw":
            bands = prepare(val, method)
            error = bands.double().sum(2).numpy()-val.iloc[:, :-1].values
            diagnostics.append(dict(method=method, reconstruction_mae_mbps=np.abs(error).mean(),
                                    reconstruction_rmse_mbps=np.sqrt(np.mean(error**2))))
        for kind in ["lstm", "gru"]:
            for seed in SEEDS:
                raw = f"{kind}_{seed}"
                key = raw if method == "raw" else f"{method}_{raw}"
                if method != "raw":
                    saved = pd.read_csv(OUT/f"{key}.csv", index_col=0, parse_dates=[0])
                    if not saved.index.equals(frame.index):
                        raise ValueError(f"Misaligned forecasts for {key}")
                    model, state = reload_model(key)
                    v = (bands-state["mean"])/state["std"]
                    replay = infer(model, v, last, state["scale"])
                    np.testing.assert_allclose(replay, saved[key], rtol=0, atol=.005)
                    frame[key] = saved[key]
                values = scores(frame.actual.values, frame[key].values)
                raw_mae = np.abs(frame.actual-frame[raw]).mean()
                runs.append(dict(method=method, network=kind, seed=seed, **values,
                                 delta_mae=values["mae"]-raw_mae))
    runs = pd.DataFrame(runs)
    summary = runs.groupby(["method", "network"]).agg(
        mae=("mae","mean"), mae_sd=("mae","std"), rmse=("rmse","mean"),
        smape_pct=("smape_pct","mean"), delta_mae=("delta_mae","mean"),
        improved_seeds=("delta_mae", lambda d: (d < 0).sum())).sort_values("mae")
    runs.to_csv(OUT/"runs.csv", index=False)
    summary.to_csv(OUT/"metrics.csv")
    pd.DataFrame(diagnostics).to_csv(OUT/"reconstruction.csv", index=False)
    frame.to_csv(OUT/"validation.csv", index_label="target_time")
    print(summary.to_string(), diagnostics, sep="\n")


if __name__ == "__main__":
    evaluate()
