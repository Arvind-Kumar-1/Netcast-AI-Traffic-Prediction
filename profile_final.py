"""CPU profiling for frozen CESNET models. Writes only to final_efficiency."""
import json
import platform
import sys
import threading
from time import perf_counter
from pathlib import Path
from evaluate_cesnet import verify, test_rows, LOCK_HASH
from freeze_cesnet import OUT as FINAL, TREES, HORIZONS, checkpoint, SEEDS, METHODS, KINDS
from validate_horizons import partitions, fit_xgb
from baseline import cesnet
from tune_neural import Predictor
from revised_vmd import decompose
from decomposition import transform
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
sys.path.append(str(Path(".energy").resolve()))
import psutil

OUT = FINAL.parent / "final_efficiency"
WATTS = 52.5
REPEATS = 3


def measured(fn):
    proc = psutil.Process()
    samples = [proc.memory_info().rss]
    stop = threading.Event()

    def monitor():
        while not stop.wait(.01):
            samples.append(proc.memory_info().rss)

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    try:
        start = perf_counter()
        result = fn()
        elapsed = perf_counter()-start
        samples.append(proc.memory_info().rss)
    finally:
        stop.set()
        worker.join()
    return result, elapsed, max(samples)/2**20, (max(samples)-samples[0])/2**20


def fit_copy(train, name):
    if name == "xgboost":
        model = fit_xgb(train, dict(depth=5, rounds=240))
        return lambda x: model.inplace_predict(x, validate_features=False)+x[:, -1]
    x = train.iloc[:, :-1]
    mu, sd = x.mean(), x.std().replace(0, 1)
    z = ((x-mu)/sd).values
    center = train.target.mean()
    w = np.linalg.solve(z.T@z+np.eye(60), z.T@(train.target.values-center))
    return ridge(mu.values, sd.values, w, center)


def ridge(mu, sd, w, center):
    return lambda x: ((x-mu)/sd)@w+center


def load_model(h, name):
    if name == "ridge":
        path = FINAL/f"ridge_{h}.npz"
        with np.load(path) as r:
            fn = ridge(r["mean"], r["std"], r["w"], r["center"])
    else:
        path = TREES/f"xgboost_{h}min.json"
        model = xgb.Booster()
        model.load_model(path)
        model.set_param({"nthread": 3})
        if model.num_boosted_rounds() != 240:
            raise ValueError("Unexpected rounds")
        def fn(x):
            return model.inplace_predict(x, validate_features=False)+x[:, -1]
    return fn, path.stat().st_size


def check(pred, ref):
    if pred.shape != ref.shape or not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise ValueError("Invalid forecast")
    diff = float(np.max(abs(pred-ref)))
    if diff > .005:
        raise ValueError(f"Forecast drift {diff}")
    return diff


def online(fn, x, ref, count):
    for i in range(20):
        fn(x[i:i+1])
    times, predictions = [], []
    ids = np.linspace(0, len(x)-1, count, dtype=int)
    for i in ids:
        row = x[i:i+1]
        start = perf_counter()
        pred = fn(row)
        times.append((perf_counter()-start)*1000)
        predictions.append(pred)
    return dict(calls=count, mean_ms=np.mean(times), p50_ms=np.median(times),
                p95_ms=np.percentile(times, 95), online_diff=check(np.concatenate(predictions), ref[ids]))


def batches(fn, x):
    return np.concatenate([fn(x[i:i+512]) for i in range(0, len(x), 512)])


def classical(y, h, rows, ref):
    train, _ = partitions(y, h)
    x = np.ascontiguousarray(rows.iloc[:, :-1].values)
    results = []
    for rep in range(REPEATS):
        for name in (["ridge", "xgboost"] if rep%2 == 0 else ["xgboost", "ridge"]):
            expected = ref[name].values
            copy, train_s, peak, growth = measured(lambda: fit_copy(train, name))
            fit_diff = check(copy(x), expected)
            del copy
            fn, size = load_model(h, name)
            timing = online(fn, x, expected, 512)
            pred, batch_s, rss, delta = measured(lambda: batches(fn, x))
            results.append(dict(horizon=h, model=name, repeat=rep+1, train_s=train_s,
                train_peak_mib=peak, train_growth_mib=growth, fit_diff=fit_diff,
                batch_s=batch_s, batch_peak_mib=rss, batch_growth_mib=delta,
                batch_diff=check(pred, expected), file_bytes=size, **timing))
            print(h, name, rep+1, train_s, timing["p50_ms"], flush=True)
    return results


def inputs(y, h):
    rows, frame = test_rows(y, h)
    ref = pd.read_csv(FINAL/f"test_{h}min.csv", index_col=0, parse_dates=[0])
    pd.testing.assert_index_equal(rows.index, ref.index, check_names=False)
    np.testing.assert_allclose(frame.actual, ref.actual)
    return rows, ref


def main():
    verify()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    env = dict(freeze=LOCK_HASH, cpu=platform.processor(), system=platform.platform(),
               python=platform.python_version(), torch=torch.__version__, xgb=xgb.__version__,
               numpy=np.__version__, threads=3, assumed_watts=WATTS, power_measured=False)
    (OUT/"environment.json").write_text(json.dumps(env, indent=2))
    y = cesnet()
    results = []
    for h in HORIZONS:
        results.extend(classical(y, h, *inputs(y, h)))
        pd.DataFrame(results).to_csv(OUT/"classical.csv", index=False)


if __name__ == "__main__":
    main()
