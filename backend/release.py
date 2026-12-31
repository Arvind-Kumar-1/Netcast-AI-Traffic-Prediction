"""Read the frozen release and join its recorded test, CPU and SHAP summaries."""
import csv
import hashlib
import json
import math

LOCK_HASH = "7769a5222d944974af470d501b26cb2a68cdae84b9d088fb406df6e7e84db291"
VERSION = "cesnet-frozen-" + LOCK_HASH[:12]
LABELS = {"xgboost":"XGBoost", "ridge":"Ridge", "persistence":"Persistence",
          "daily":"Daily naive", "raw_lstm":"Raw LSTM", "raw_gru":"Raw GRU",
          "haar_lstm":"Haar LSTM", "haar_gru":"Haar GRU",
          "vmd_lstm":"Revised VMD-LSTM", "vmd_gru":"Revised VMD-GRU"}


def manifest(root):
    data = (root/"experiments/cesnet/final_test/freeze.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != LOCK_HASH:
        raise ValueError("Unexpected freeze")
    return json.loads(data)


def verified_bytes(root, path):
    expected = manifest(root)["sha256"][path.relative_to(root).as_posix()]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Checkpoint differs from the frozen release")
    return data


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def number(row, key):
    value = float(row[key])
    if not math.isfinite(value) or value < 0:
        raise ValueError(key)
    return value


def benchmarks(root):
    lock = manifest(root)
    base = root/"experiments/cesnet"
    for path in ("final_efficiency/environment.json", "final_shap/audit.json"):
        if json.loads((base/path).read_text())["freeze"] != LOCK_HASH:
            raise ValueError("Mismatched experiment")
    scores = records(base/"final_test/metrics.csv")
    timings = {(int(r["horizon"]),r["model"]): r for r in records(base/"final_efficiency/metrics.csv")}
    importance = records(base/"final_shap/importance.csv")
    groups = []
    for h in lock["horizons"]:
        models = []
        for r in scores:
            if int(r["horizon"]) != h:
                continue
            name = r["model"]
            if int(r["n"]) != lock["test_n"]:
                raise ValueError("Unexpected target count")
            metrics = dict(id=name, name=LABELS[name], mae=number(r,"mae_mean"),
                           rmse=number(r,"rmse_mean"), smape_pct=number(r,"smape_pct_mean"),
                           runs=5 if r["mae_std"] else 1)
            if name not in ("daily","persistence"):
                timing = timings[h,name]
                if not math.isclose(number(timing,"mae_mean"), metrics["mae"]):
                    raise ValueError("Mismatched timing row")
                metrics.update({k:number(timing,k) for k in ("p50_ms","p95_ms","batch_s","batch_peak_mib","file_bytes")})
            models.append(metrics)
        if sorted(m["id"] for m in models) != sorted(LABELS):
            raise ValueError("Incomplete benchmark")
        shap = {}
        for regime in ("all","low","middle","high"):
            rows = [dict(age=int(r["minutes_before_origin"]), feature=r["feature"],
                         mean_abs_mbps=number(r,"mean_abs_shap_mbps"), n=int(r["n"]))
                    for r in importance if int(r["horizon"]) == h and r["regime"] == regime]
            if sorted(r["age"] for r in rows) != list(range(60)) or any(
                    r["feature"] != f"lag_{h+r['age']}" for r in rows):
                raise ValueError("Invalid lag summary")
            shap[regime] = sorted(rows, key=lambda r:-r["mean_abs_mbps"])
        groups.append(dict(horizon_minutes=h, models=sorted(models,key=lambda m:m["mae"]), shap=shap))
    return dict(dataset="CESNET-AGG23", period="test", targets=lock["test_n"],
                test_start=lock["test_start"], test_end=lock["end"], artifact_version=VERSION,
                freeze_sha256=LOCK_HASH, horizons=groups)
