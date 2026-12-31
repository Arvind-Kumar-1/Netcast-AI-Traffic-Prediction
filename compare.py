"""Direct 15-minute prediction with a fixed ridge regression reference."""
import numpy as np
import pandas as pd
from pathlib import Path
from baseline import boundaries, cesnet, forecasts, scores
from explore import windows


def split_windows(y):
    cut, stop = boundaries(len(y))
    y = y.iloc[:stop]
    data = windows(y)
    # The first validation prediction is issued 15 minutes before its target.
    train = data.loc[data.index <= y.index[cut-15]]
    val = data.loc[data.index >= y.index[cut]]
    return train, val


def compare(y):
    train, val = split_windows(y)
    y = y.iloc[:boundaries(len(y))[1]]
    x = train.drop(columns="target")
    mean, scale = x.mean(), x.std().replace(0, 1)
    z = ((x - mean) / scale).to_numpy()
    center = train.target.mean()
    weights = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (train.target.to_numpy()-center))
    frame = forecasts(y)
    frame["weekly"] = y.shift(7*1440)
    frame["ridge"] = ((val[x.columns]-mean)/scale) @ weights + center
    return frame.loc[val.index].dropna()


if __name__ == "__main__":
    result = compare(cesnet())
    summary = pd.DataFrame({m: scores(result.actual.to_numpy(), result[m].to_numpy())
                            for m in ["persistence", "daily", "weekly", "ridge"]}).T
    out = Path("experiments/cesnet/comparison_15min")
    out.mkdir(exist_ok=True, parents=True)
    summary.to_csv(out/"metrics.csv", index_label="model")
    result.to_csv(out/"validation.csv", index_label="target_time")
    print(len(result), summary, sep="\n")
