"""CPU benchmark. CodeCarbon fallback power is a scenario, not a meter."""
import sys
from pathlib import Path
import gc
import json
import threading
from time import perf_counter

sys.path[:0] = [str(Path(p).resolve()) for p in (".energy", ".packages")]
import psutil
import torch
import numpy as np
import pandas as pd
import xgboost as xgb
import statsmodels.api as sm
from baseline import cesnet, boundaries, scores
from compare import split_windows
from phase2 import integrate
from phase3 import Predictor, prepare, transform, BASE, OUT as PREVIOUS

OUT = Path("experiments/cesnet/efficiency_15min")
MODELS = ["ridge", "arima", "xgboost", "lstm", "gru", "haar_lstm",
          "haar_gru", "vmd_lstm", "vmd_gru"]


def scenario():
    from codecarbon import OfflineEmissionsTracker
    tracker = OfflineEmissionsTracker(country_iso_code="USA", save_to_file=False,
                                      tracking_mode="process", measure_power_secs=1,
                                      log_level="warning")
    tracker.start()
    try:
        tracker.start_task("power_defaults")
        sum(range(50000000))
        info = tracker.stop_task()
    finally:
        tracker.stop()
    return dict(cpu=info.cpu_model, cpu_w=info.cpu_power, ram_w=info.ram_power,
                codecarbon=info.codecarbon_version, torch=torch.__version__,
                python=sys.version, threads=3, mode="fixed CPU + RAM scenario, excludes GPU")


def neural(name, train, seed):
    method, _, kind = name.rpartition("_")
    start = perf_counter()
    raw = torch.tensor(train.iloc[:, :-1].values, dtype=torch.float32)
    scale = raw.std()
    target = (torch.tensor(train.target.values, dtype=torch.float32)-raw[:, -1])/scale
    t = perf_counter()
    x = prepare(train, method) if method else raw
    decomp = perf_counter()-t if method else 0
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clamp_min(1e-6)
    x = (x-mean)/std
    prep = perf_counter()-start
    torch.manual_seed(seed)
    model = Predictor(kind, 3 if method else 1)
    opt = torch.optim.Adam(model.parameters(), lr=.005)
    for _ in range(3):
        for idx in torch.randperm(len(x)).split(512):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x[idx]), target[idx])
            loss.backward()
            opt.step()
    model.eval()

    @torch.no_grad()
    def predict(b):
        values = torch.tensor(b, dtype=torch.float32)
        z = torch.tensor(transform(b, method), dtype=torch.float32) if method else values
        return (values[:, -1]+scale*model((z-mean)/std)).numpy()

    return predict, sum(p.numel() for p in model.parameters()), prep, decomp


def fit(name, train, seed, history):
    start = perf_counter()
    if name == "arima":
        d = history.diff()
        design = pd.concat([d.shift(i) for i in range(6)], axis=1).dropna()
        prep = perf_counter()-start
        coef = sm.OLS(design.iloc[:, 0].values, design.iloc[:, 1:].values).fit().params
        return lambda b: integrate(b, coef), 5, prep, 0
    if name == "ridge":
        x = train.drop(columns="target")
        mean, std = x.mean(), x.std().replace(0, 1)
        z = ((x-mean)/std).to_numpy()
        center = train.target.mean()
        mu, sd = mean.values, std.values
        prep = perf_counter()-start
        w = np.linalg.solve(z.T@z+np.eye(60), z.T@(train.target.to_numpy()-center))
        return lambda b: ((b-mu)/sd)@w+center, 61, prep, 0
    if name == "xgboost":
        dm = xgb.DMatrix(train.iloc[:, :-1], label=train.target-train.lag_15, nthread=3)
        prep = perf_counter()-start
        model = xgb.train(dict(objective="reg:squarederror", tree_method="hist",
                          max_depth=5, eta=.08, nthread=3, seed=41), dm, 120)
        return lambda b: b[:, -1]+model.inplace_predict(b, validate_features=False), None, prep, 0
    return neural(name, train, seed)


def measure(name, train, seed, history, val, reference):
    gc.collect()
    proc = psutil.Process()
    rss = [proc.memory_info().rss]
    stop = threading.Event()

    def sample():
        while not stop.wait(.01):
            rss.append(proc.memory_info().rss)

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        start = perf_counter()
        fn, params, prep, decomp = fit(name, train, seed, history)
        total = perf_counter()-start
        rss.append(proc.memory_info().rss)
    finally:
        stop.set()
        worker.join()
    x = np.ascontiguousarray(val.iloc[:, :-1].values)
    for i in range(20):
        fn(x[i:i+1])
    latency = []
    for i in np.linspace(0, len(x)-1, 512, dtype=int):
        t = perf_counter()
        fn(x[i:i+1])
        latency.append((perf_counter()-t)*1000)
    t = perf_counter()
    pred = np.concatenate([fn(x[i:i+512]) for i in range(0,len(x),512)])
    batch = perf_counter()-t
    key = name if name in MODELS[:3] else f"{name}_{seed}"
    drift = np.max(np.abs(pred-reference[key].values))
    return dict(model=name, seed=seed, parameters=params, train_s=total,
                prepare_s=prep, decomposition_s=decomp, fit_s=total-prep,
                rss_peak_mib=max(rss)/2**20, rss_growth_mib=(max(rss)-rss[0])/2**20,
                p50_ms=np.median(latency), p95_ms=np.percentile(latency,95),
                mean_ms=np.mean(latency), batch_s=batch, replay_max_diff_mbps=drift,
                **scores(val.target.values, pred))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    power = scenario()
    print(power, flush=True)
    (OUT/"environment.json").write_text(json.dumps(power, indent=2))
    y = cesnet()
    train, val = split_windows(y)
    history = y.iloc[:boundaries(len(y))[0]-14]
    ref = pd.read_csv(PREVIOUS/"validation.csv", index_col=0, parse_dates=[0])
    pd.testing.assert_series_equal(val.target, ref.actual, check_names=False)
    torch.optim.Adam(Predictor("gru").parameters())
    rows = []
    for seed in [41,42,43]:
        for name in np.random.default_rng(seed).permutation(MODELS):
            r = measure(str(name), train, seed, history, val, ref)
            rows.append(r)
            pd.DataFrame(rows).to_csv(OUT/"runs.csv", index=False)
            print(seed, name, round(r["train_s"],3), r["replay_max_diff_mbps"], flush=True)
