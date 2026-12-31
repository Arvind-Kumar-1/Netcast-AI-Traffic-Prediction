"""Lock the validation-selected CESNET benchmark before evaluating the holdout."""
import hashlib
import json
from pathlib import Path
import numpy as np
from baseline import cesnet, boundaries
from validate_horizons import partitions, OUT as TREES
from revised_vmd import CONFIG
from download import ARCHIVE

ROOT = Path("experiments/cesnet")
OUT = ROOT / "final_test"
LOCK = OUT / "freeze.json"
HORIZONS = (5, 15, 60)
SEEDS = range(41, 46)
METHODS = ("raw", "haar", "vmd")
KINDS = ("lstm", "gru")
BLOCKS = (60, 360, 1440)


def checkpoint(h, key):
    if h == 15:
        return ROOT / "tuned_neural_15min" / f"{key}.pt"
    return ROOT / "neural_horizons" / f"{h}min_{key}.pt"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze():
    if LOCK.exists():
        raise FileExistsError("Existing freeze must be preserved")
    OUT.mkdir(parents=True, exist_ok=True)
    y = cesnet()
    cut, stop = boundaries(len(y))
    files = [ARCHIVE] + [Path(f"{name}.py") for name in (
        "freeze_cesnet", "baseline", "validate_horizons", "explore", "tune_neural",
        "recurrent", "phase3", "decomposition", "revised_vmd", "download")]
    fits = {}
    for h in HORIZONS:
        train, _ = partitions(y, h)
        fits[h] = dict(n=len(train), last_label=str(train.index[-1]))
        x = train.iloc[:, :-1]
        mean, std = x.mean(), x.std().replace(0, 1)
        z = ((x-mean)/std).values
        center = train.target.mean()
        w = np.linalg.solve(z.T@z+np.eye(60), z.T@(train.target.values-center))
        ridge = OUT / f"ridge_{h}.npz"
        np.savez(ridge, mean=mean.values, std=std.values, w=w, center=center)
        files.extend([ridge, TREES / f"xgboost_{h}min.json"])
        files.extend(checkpoint(h, f"{m}_{k}_{s}") for m in METHODS for k in KINDS for s in SEEDS)
    protocol = dict(primary="xgboost at each horizon by validation MAE", refit=False,
        validation_start=str(y.index[cut]), test_start=str(y.index[stop]), end=str(y.index[-1]),
        test_n=len(y)-stop, fits=fits, horizons=HORIZONS, history=60,
        sampling="Rolling minute origins. Require complete history, target and daily lag per horizon.",
        baselines=["persistence", "daily (1440 minutes)", "standardized ridge alpha 1"],
        xgboost=dict(depth=5, rounds=240, eta=.08, seed=41, target="residual"),
        neural=dict(methods=METHODS, kinds=KINDS, seeds=list(SEEDS), epochs=3, hidden=12,
                    batch=512, rate=.005, target="residual", vmd=CONFIG),
        metrics="MAE primary, RMSE and sMAPE secondary. Mean of seed metrics and sample SD.",
        contrasts="XGBoost minus every comparator and decomposition minus raw within architecture. Average absolute errors across seeds before paired differences.",
        intervals=dict(block_minutes=BLOCKS, primary_block=360, draws=2000, seed=41,
                       method="95% circular moving block percentile, descriptive"),
        sha256={p.as_posix(): digest(p) for p in files})
    with LOCK.open("x") as f:
        json.dump(protocol, f, indent=2)
    print(digest(LOCK), protocol["test_start"], protocol["end"], protocol["test_n"])


if __name__ == "__main__":
    freeze()
