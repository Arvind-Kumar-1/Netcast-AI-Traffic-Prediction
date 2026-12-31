"""Fixed classical models and comparison on a common set of origins."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from baseline import boundaries, cesnet, scores
from compare import compare, split_windows
from recurrent import OUT, SEEDS

if Path(".packages").is_dir():
    sys.path.insert(0, str(Path(".packages").resolve()))


def integrate(history, coefficients, horizon=15):
    # Conditional ARIMA(p,1,0) without drift, recursively forecasting differences.
    changes = np.diff(history[:, -len(coefficients)-1:], axis=1)[:, ::-1]
    level = history[:, -1].copy()
    for _ in range(horizon):
        delta = changes @ coefficients
        level += delta
        changes = np.column_stack((delta, changes[:, :-1]))
    return level


def classical(y):
    import statsmodels.api as sm
    import xgboost as xgb
    train, val = split_windows(y)
    cut, _ = boundaries(len(y))
    diff = y.iloc[:cut-15+1].diff()
    # Lag before dropping gaps to avoid joining unrelated traffic segments.
    design = pd.concat([diff.shift(i) for i in range(6)], axis=1).dropna()
    coef = sm.OLS(design.iloc[:, 0].values, design.iloc[:, 1:].values).fit().params
    np.save(OUT/"arima.npy", coef)
    x, v = train.iloc[:, :-1], val.iloc[:, :-1]
    result = pd.DataFrame(index=val.index)
    result["arima"] = integrate(v.values, coef)
    params = dict(objective="reg:squarederror", tree_method="hist", max_depth=5,
                  eta=.08, nthread=3, seed=41)
    dm = xgb.DMatrix(x, label=train.target-x.lag_15)
    model = xgb.train(params, dm, num_boost_round=120)
    result["xgboost"] = v.lag_15 + model.predict(xgb.DMatrix(v))
    model.save_model(OUT/"xgboost.json")
    return result


def summarize(frame):
    rows = []
    for col in frame.drop(columns=["actual", "origin"]):
        model, _, seed = col.partition("_")
        rows.append(dict(model=model, seed=seed,
                         **scores(frame.actual.values, frame[col].values)))
    runs = pd.DataFrame(rows)
    grouped = runs.groupby("model")
    means = grouped[["mae", "rmse", "smape_pct"]].mean()
    means["runs"] = grouped.size()
    means["mae_sd"] = grouped.mae.std()
    return runs, means.sort_values("mae")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    y = cesnet()
    frame = compare(y)
    other = classical(y)
    if not other.index.equals(frame.index):
        raise ValueError("Classical validation timestamps differ")
    frame = frame.join(other)
    frame.to_csv(OUT/"classical.csv", index_label="target_time")
    for kind in ["lstm", "gru"]:
        for seed in SEEDS:
            key = f"{kind}_{seed}"
            data = pd.read_csv(OUT/f"{key}.csv", parse_dates=[0], index_col=0)
            if not data.index.equals(frame.index):
                raise ValueError(f"Validation timestamps differ for {key}")
            frame[key] = data[key]
    if not np.isfinite(frame.drop(columns="origin").values).all():
        raise ValueError("Missing or invalid observations")
    runs, means = summarize(frame)
    runs.to_csv(OUT/"runs.csv", index=False)
    means.to_csv(OUT/"metrics.csv")
    frame.to_csv(OUT/"validation.csv", index_label="target_time")
    print(len(frame), means, sep="\n")
