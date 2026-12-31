"""Replay the locked CESNET models on rolling test origins."""
import json
from pathlib import Path
from freeze_cesnet import (LOCK, OUT, TREES, HORIZONS, SEEDS, METHODS, KINDS,
                           BLOCKS, checkpoint, digest, CONFIG)
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from baseline import cesnet, boundaries, forecasts, scores
from explore import windows
from validate_horizons import bootstrap
from tune_neural import features, Predictor, forecast

LOCK_HASH = "7769a5222d944974af470d501b26cb2a68cdae84b9d088fb406df6e7e84db291"


def verify():
    if digest(LOCK) != LOCK_HASH:
        raise ValueError("Changed freeze manifest")
    protocol = json.loads(LOCK.read_text())
    for path, expected in protocol["sha256"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed frozen input {path}")
    return protocol


def test_rows(y, h):
    _, stop = boundaries(len(y))
    rows = windows(y, horizon=h).loc[y.index[stop]:]
    frame = forecasts(y, h).loc[rows.index].dropna().copy()
    rows = rows.loc[frame.index]
    np.testing.assert_array_equal(rows.iloc[:, -2], y.loc[frame.origin])
    return rows, frame


def evaluate():
    protocol = verify()
    torch.set_num_threads(3)
    y = cesnet()
    if str(y.index[boundaries(len(y))[1]]) != protocol["test_start"]:
        raise ValueError("Changed test boundary")
    sets = {h: test_rows(y, h) for h in HORIZONS}
    # Identical histories across horizons need only one decomposition per origin.
    histories = pd.concat([r.iloc[:, :-1].set_axis(range(60), axis=1).set_axis(f.origin)
                           for r, f in sets.values()]).sort_index()
    histories = histories.loc[~histories.index.duplicated()].copy()
    histories["target"] = np.nan  # features discards the label
    cache = {m: features(histories, m) for m in METHODS}
    print("Prepared", len(histories), "origins", flush=True)
    runs, intervals = [], []
    for h, (rows, frame) in sets.items():
        x = rows.iloc[:, :-1]
        idx = histories.index.get_indexer(frame.origin)
        np.testing.assert_array_equal(histories.iloc[idx, :-1].values, x.values)
        with np.load(OUT / f"ridge_{h}.npz") as r:
            frame["ridge"] = ((x.values-r["mean"])/r["std"])@r["w"]+r["center"]
        tree = xgb.Booster(params={"nthread": 3})
        tree.load_model(TREES / f"xgboost_{h}min.json")
        frame["xgboost"] = tree.predict(xgb.DMatrix(x))+frame.persistence.values
        groups = {k: [k] for k in ("persistence", "daily", "ridge", "xgboost")}
        for m in METHODS:
            inputs = cache[m][idx]
            for k in KINDS:
                name = f"{m}_{k}"
                groups[name] = []
                for s in SEEDS:
                    key = f"{name}_{s}"
                    state = torch.load(checkpoint(h, key), map_location="cpu", weights_only=True)
                    if (state["method"], state["kind"], state["seed"], state.get("horizon", 15),
                        state["learning_rate"], state["vmd_config"]) != (
                            m, k, s, h, .005, CONFIG if m == "vmd" else None):
                        raise ValueError(key)
                    model = Predictor(k, 1 if m == "raw" else 3)
                    model.load_state_dict(state["weights"])
                    frame[key] = forecast(model, state, inputs, rows).astype(float)
                    groups[name].append(key)
        if not np.isfinite(frame.drop(columns="origin").values).all():
            raise ValueError("Incomplete predictions")
        frame.to_csv(OUT / f"test_{h}min.csv", index_label="target_time")
        errors = {}
        for name, keys in groups.items():
            errors[name] = frame[keys].sub(frame.actual, axis=0).abs().mean(axis=1)
            for key in keys:
                runs.append(dict(horizon=h, model=name, run=key, n=len(frame),
                                 **scores(frame.actual.values, frame[key].values)))
        pairs = [("xgboost", b) for b in groups if b != "xgboost"]
        pairs.extend((f"{m}_{k}", f"raw_{k}") for k in KINDS for m in ("haar", "vmd"))
        for a, b in pairs:
            delta = errors[a]-errors[b]
            for block in BLOCKS:
                lo, hi = bootstrap(delta, block)
                intervals.append(dict(horizon=h, model=a, reference=b, block=block,
                                      delta_mae=delta.mean(), lower=lo, upper=hi))
        print("Scored", h, len(frame), flush=True)
    data = pd.DataFrame(runs)
    data.to_csv(OUT / "runs.csv", index=False)
    summary = data.groupby(["horizon", "model", "n"])[["mae", "rmse", "smape_pct"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(OUT / "metrics.csv")
    pd.DataFrame(intervals).to_csv(OUT / "intervals.csv", index=False)
    print(summary.round(2).to_string())


if __name__ == "__main__":
    evaluate()
