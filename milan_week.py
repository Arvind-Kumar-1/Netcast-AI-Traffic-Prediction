"""Week-ahead Milan reproduction with explicit notebook and causal protocols."""
import argparse
import itertools
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(".packages").resolve()))
from statsmodels.tsa.statespace.sarimax import SARIMAX

SOURCE = Path("datasets/raw/milan/reference")
OUT = Path("experiments/milan_week")
TRAIN, ORIGIN, WEEK, WINDOW = 1200, 1320, 168, 24


def data():
    ids = np.loadtxt(SOURCE / "ID_labels.csv", delimiter=",")
    matrix = pd.read_csv(SOURCE / "matrixTS.csv", header=None).to_numpy()
    if ids[60] != 1051 or matrix.shape[1] != ORIGIN + WEEK:
        raise ValueError("Unexpected reference data")
    neighbors = [950, 951, 952, 1050, 1051, 1052, 1150, 1151, 1152]
    grid = np.column_stack([
        np.loadtxt(SOURCE / f"CellID{cell}.csv") if cell in neighbors[:3]
        else matrix[np.flatnonzero(ids == cell)[0]]
        for cell in neighbors
    ])
    if not np.isfinite(grid).all():
        raise ValueError("Incomplete reference neighborhood")
    return grid


def trend_seasonal(series):
    weights = np.r_[.5, np.ones(23), .5] / 24
    centered = np.convolve(series, weights, mode="valid")
    offsets = [np.arange(24 + h, len(series) - 12, 24) for h in range(24)]
    seasonal = np.array([(series[i] - centered[i - 12]).mean() for i in offsets])
    trend = np.convolve(np.pad(series, 12, mode="edge"), np.ones(25) / 25, mode="valid")
    return trend + np.resize(seasonal - seasonal.mean(), len(series))


def sarima(series, name, published=None):
    scale, mean = series.std(), series.mean()
    z = (series - mean) / scale
    trials, best = [], None
    orders = list(itertools.product(range(2), repeat=3))
    candidates = [published] if published else itertools.product(orders, repeat=2)
    for order, seasonal in candidates:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = SARIMAX(z, order=order, seasonal_order=(*seasonal, 24),
                                 enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                aic = result.aic
                converged = result.mle_retvals["converged"]
                if np.isfinite(aic) and (best is None or aic < best.aic):
                    best = result
                error = ""
            except (ValueError, np.linalg.LinAlgError) as exc:
                aic, converged, error = np.nan, False, str(exc)
        trials.append(dict(order=str(order), seasonal=str((*seasonal, 24)), aic=aic,
                           converged=converged, warnings=len(caught), error=error))
    pd.DataFrame(trials).to_csv(OUT / f"{name}_aic.csv", index=False)
    if best is None:
        raise ValueError("No finite AIC")
    print(name, best.model.order, best.model.seasonal_order, best.aic,
          "converged", best.mle_retvals["converged"], flush=True)
    return np.asarray(best.forecast(WEEK)) * scale + mean


def neural(grid, kind, protocol, epochs):
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(41)
    cnn = kind == "cnn"
    series = grid if cnn else grid[:, 4:5]
    mean, scale = series[:TRAIN].mean(0), series[:TRAIN].std(0)
    z = torch.tensor((series - mean) / scale, dtype=torch.float32)
    fit_end = TRAIN + WINDOW if protocol == "notebook" else TRAIN
    origin = ORIGIN + WINDOW - 1 if protocol == "notebook" else ORIGIN
    x = torch.stack([z[i-WINDOW:i] for i in range(WINDOW, fit_end)])
    y = z[WINDOW:fit_end]
    if cnn:
        model = nn.Sequential(
            nn.Flatten(start_dim=1), nn.Unflatten(1, (1, 24, 3, 3)),
            nn.Conv3d(1, 32, (1, 2, 2), padding="same"),
            nn.ReLU(), nn.AvgPool3d((2, 2, 2), stride=(2, 2, 2), ceil_mode=True, count_include_pad=False),
            nn.Conv3d(32, 32, (1, 2, 2)), nn.ReLU(), nn.AvgPool3d((2, 1, 1)),
            nn.Flatten(), nn.Linear(192, 32), nn.ReLU(), nn.Linear(32, 9))
    else:
        class Recurrent(nn.Module):
            def __init__(self):
                super().__init__()
                layer = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[kind]
                self.body = layer(1, 64, num_layers=2, batch_first=True)
                self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

            def forward(self, sequence):
                return self.head(self.body(sequence)[0][:, -1])
        model = Recurrent()
    opt = torch.optim.Adam(model.parameters(), lr=.0001, eps=1e-7)
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(x)).split(32):
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(x[batch]), y[batch])
            loss.backward()
            opt.step()
    model.eval()
    history = z[origin-WINDOW:origin].clone()
    predictions = []
    with torch.no_grad():
        for _ in range(WEEK):
            prediction = model(history[None])[0]
            predictions.append(prediction.numpy())
            history = torch.cat([history[1:], prediction[None]])
    values = np.array(predictions) * scale + mean
    return values[:, 4 if cnn else 0]


def save(name, values, actual):
    if values.shape != actual.shape or not np.isfinite(values).all():
        raise ValueError(f"Invalid forecast for {name}")
    pd.DataFrame(dict(hour=np.arange(ORIGIN, ORIGIN + WEEK), actual=actual, prediction=values)).to_csv(
        OUT / f"{name}.csv", index=False)
    error = values - actual
    print(name, "MAE", abs(error).mean(), "MSE", (error**2).mean(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["sarima", "decomposed", "lstm", "gru", "rnn", "cnn", "naive"])
    parser.add_argument("--epochs", type=int, default=1000)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    grid = data()
    series = grid[:, 4]
    actual = series[ORIGIN:]
    if args.model == "sarima":
        save("sarima_notebook_grid", sarima(series[:ORIGIN], "sarima_notebook_grid"), actual)
        save("sarima_published_order", sarima(series[:ORIGIN], "sarima_published_order",
             ((2, 0, 2), (1, 1, 2))), actual)
    elif args.model == "decomposed":
        for protocol, source in [("notebook", series), ("causal", series[:ORIGIN])]:
            name = f"decomposed_{protocol}"
            save(name, sarima(trend_seasonal(source)[:ORIGIN], name,
                 ((2, 0, 1), (1, 0, 1))), actual)
    elif args.model == "naive":
        save("weekly_naive", series[ORIGIN-WEEK:ORIGIN], actual)
    else:
        for protocol in ["notebook", "causal"]:
            save(f"{args.model}_{protocol}_{args.epochs}epochs",
                 neural(grid, args.model, protocol, args.epochs), actual)


if __name__ == "__main__":
    main()
