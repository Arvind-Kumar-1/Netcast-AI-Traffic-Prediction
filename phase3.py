"""Run all four decomposition variants on the fixed Phase 2 split."""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from baseline import cesnet, scores
from compare import split_windows
from recurrent import Predictor, SEEDS, OUT as BASE
from decomposition import transform

OUT = Path("experiments/cesnet/decomposition_15min")


def prepare(rows, method):
    x = rows.iloc[:, :-1].to_numpy()
    result = np.empty((*x.shape, 3), dtype=np.float32)
    for i in range(0, len(x), 512):
        result[i:i+512] = transform(x[i:i+512], method)
    return torch.from_numpy(result)


def infer(model, x, last, scale):
    model.eval()
    with torch.no_grad():
        return (last + scale*torch.cat([model(b) for b in x.split(512)])).numpy()


def run(train, val, method):
    start = perf_counter()
    a, b = prepare(train, method), prepare(val, method)
    mean = a.mean((0, 1))
    std = a.std((0, 1)).clamp_min(1e-6)
    x, v = (a-mean)/std, (b-mean)/std
    scale = torch.tensor(train.iloc[:, :-1].values, dtype=torch.float32).std()
    target = torch.tensor(train.target.values, dtype=torch.float32)
    target = (target-torch.tensor(train.lag_15.values, dtype=torch.float32))/scale
    last = torch.tensor(val.lag_15.values, dtype=torch.float32)
    print(method, "preparation seconds", perf_counter()-start, flush=True)
    for seed in SEEDS:
        for kind in ["lstm", "gru"]:
            key = f"{method}_{kind}_{seed}"
            torch.manual_seed(seed)
            model = Predictor(kind, 3)
            optimizer = torch.optim.Adam(model.parameters(), lr=.005)
            start = perf_counter()
            for _ in range(3):
                for idx in torch.randperm(len(x)).split(512):
                    optimizer.zero_grad()
                    loss = torch.nn.functional.mse_loss(model(x[idx]), target[idx])
                    loss.backward()
                    optimizer.step()
            elapsed = perf_counter()-start
            pred = infer(model, v, last, scale)
            if not np.isfinite(pred).all():
                raise ValueError(key)
            torch.save(dict(weights=model.state_dict(), mean=mean, std=std, scale=scale,
                            method=method, kind=kind, seed=seed), OUT/f"{key}.pt")
            pd.Series(pred.astype(float), index=val.index, name=key).to_csv(
                OUT/f"{key}.csv", index_label="target_time")
            print(key, round(elapsed, 2), scores(val.target.values, pred), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    train, val = split_windows(cesnet())
    reference = pd.read_csv(BASE/"validation.csv", index_col=0, parse_dates=[0])
    pd.testing.assert_series_equal(val.target, reference.actual, check_names=False)
    for method in ("haar", "vmd"):
        run(train, val, method)
