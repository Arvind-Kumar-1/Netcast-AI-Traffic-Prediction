"""Rolling forecasts on a regular one-minute grid."""
import numpy as np
import pandas as pd
from pathlib import Path


def forecasts(series, horizon=15):
    if not 1 <= horizon <= 1440:
        raise ValueError("Horizon must be between 1 and 1440 minutes")
    if not series.index.to_series().diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all():
        raise ValueError("Expected a regular one-minute grid")
    frame = pd.DataFrame({
        "actual": series,
        "persistence": series.shift(horizon),
        "daily": series.shift(1440),
    })
    frame["origin"] = series.index - pd.Timedelta(minutes=horizon)
    return frame


def scores(y, pred):
    error = np.abs(y - pred)
    denom = np.abs(y) + np.abs(pred)
    ratio = np.divide(error, denom, out=np.zeros(len(y)), where=denom != 0)
    return dict(mae=float(error.mean()), rmse=float(np.sqrt((error**2).mean())),
                smape_pct=float(200 * ratio.mean()))


def boundaries(n):
    return int(n*.7), int(n*.85)


def evaluate(series, horizon=15, name="traffic"):
    frame = forecasts(series, horizon)
    start, stop = boundaries(len(frame))
    # Reserve the final 15% until experiments and hyperparameters are fixed.
    valid = frame.iloc[start:stop].dropna()
    if valid.empty:
        raise ValueError("No complete validation forecasts")
    print("Validation", len(valid), "of", stop-start, "targets")
    summary = pd.DataFrame({
        model: scores(valid.actual.to_numpy(), valid[model].to_numpy())
        for model in ["persistence", "daily"]
    }).T
    out = Path("experiments") / name / f"baseline_{horizon}min"
    out.mkdir(exist_ok=True, parents=True)
    summary.to_csv(out / "metrics.csv", index_label="model")
    valid.to_csv(out / "validation.csv", index_label="target_time")
    print(summary)


def cesnet():
    from zipfile import ZipFile
    from download import ARCHIVE, verify
    verify(ARCHIVE.read_bytes())
    with ZipFile(ARCHIVE) as archive, archive.open("CESNET-AGG23.csv") as stream:
        data = pd.read_csv(stream, usecols=["time", "bytes", "byte_rate"],
                           parse_dates=["time"], index_col="time")
    if not data.index.is_unique or not data.index.equals(data.index.floor("min")):
        raise ValueError("Unexpected CESNET timestamps")
    if not np.allclose(data.byte_rate * 60, data.bytes):
        raise ValueError("Unexpected CESNET rate units")
    y = data.byte_rate.sort_index().asfreq("min") * 8 / 1e6
    print(len(data), "observations. Missing minutes:", y.index[y.isna()][:10], y.isna().sum())
    return y


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--cesnet", action="store_true")
    source.add_argument("--csv", type=Path)
    parser.add_argument("--horizon", type=int, default=15)
    args = parser.parse_args()
    if args.cesnet:
        evaluate(cesnet(), args.horizon, "cesnet")
    elif args.demo:
        print("Synthetic demo only")
        t = np.arange(14 * 1440)
        y = pd.Series(50 + 20*np.sin(2*np.pi*t/1440) + np.random.default_rng(42).normal(0, 2, len(t)),
                      index=pd.date_range("2023-01-01", periods=len(t), freq="min", tz="UTC"))
        evaluate(y, args.horizon, "synthetic")
    else:
        data = pd.read_csv(args.csv)
        data.index = pd.to_datetime(data.timestamp, utc=True, errors="raise")
        if data.index.hasnans or not data.index.is_unique or not data.index.equals(data.index.floor("min")):
            raise ValueError("Expected unique minute timestamps")
        y = data["mbps"].astype(float).sort_index()
        if (y < 0).any() or np.isinf(y).any():
            raise ValueError("Invalid throughput")
        evaluate(y.asfreq("min"), args.horizon, "csv_" + args.csv.stem)
