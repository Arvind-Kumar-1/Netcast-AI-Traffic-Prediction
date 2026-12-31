"""Validate the frozen benchmark and export publication tables and chart."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

FINAL = Path("experiments/cesnet/final_test")
OUT = FINAL.parent/"final_efficiency"
REPORT = Path("reports/cesnet")
CLASSICAL = ["xgboost", "ridge"]
NEURAL = [f"{m}_{k}" for m in ("raw", "haar", "vmd") for k in ("lstm", "gru")]
NAMES = ["XGBoost", "Ridge", "Raw LSTM", "Raw GRU", "Haar LSTM", "Haar GRU", "VMD LSTM", "VMD GRU"]


def validate(data, neural):
    models = NEURAL if neural else CLASSICAL
    expected = {(h, model, rep) for h in (5, 15, 60) for model in models
                for rep in (range(41, 46) if neural else range(1, 4))}
    keys = list(zip(data.horizon, data.model, data.repeat))
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Missing or duplicate measurements")
    values = data.drop(columns="model").to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid measurement")
    if data.filter(regex="_diff$").max().max() > .005:
        raise ValueError("Forecast drift")
    if (data.p95_ms < data.p50_ms).any() or (data.calls != (128 if neural else 512)).any():
        raise ValueError("Invalid latency sample")
    if neural and not np.allclose(data.batch_s, data.prep_s+data.forward_s):
        raise ValueError("Missing transform cost")


def summarize(data, watts):
    result = data.groupby(["horizon", "model"]).median(numeric_only=True).drop(columns="repeat")
    result["online_1000_scenario_wh"] = result.mean_ms*watts/3600
    result["batch_scenario_wh"] = result.batch_s*watts/3600
    result["train_scenario_wh"] = result.train_s*watts/3600
    return result


def chart(metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.4))
    fig.subplots_adjust(left=.12, right=.98, top=.75, bottom=.18, wspace=.22)
    fig.text(.03,.91,"CESNET   /   CPU latency and forecast error", fontsize=17, weight="bold")
    fig.text(.03,.84,"Bars show median latency on a log scale. Numbers at right show held-out MAE in Mbps.", color="#44566a")
    for i, (h, ax) in enumerate(zip((5, 15, 60), axes)):
        rows = metrics.loc[h].loc[CLASSICAL+NEURAL]
        ax.set_xscale("log")
        ax.set_xlim(.001, max(100, metrics.p50_ms.max()*8))
        ax.set_ylim(7.6, -.6)
        ax.set_yticks(range(8), NAMES if i == 0 else [""]*8)
        ax.set_title(f"{h} minutes", weight="bold", loc="left")
        ax.barh(range(8), rows.p50_ms-.001, left=.001, height=.5,
                color=["#13527d"]*2+["#657a8f"]*2+["#007965"]*2+["#ad5124"]*2)
        for j, value in enumerate(rows.mae_mean):
            ax.text(.99, j, f"{value:.1f}", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=9, backgroundcolor="white")
        ax.set_xticks([.001,.01,.1,1,10],["0.001","0.01","0.1","1","10"])
        ax.grid(axis="x", alpha=.14)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Single forecast (ms)")
    fig.text(.03,.03,"Warm CPU calls include window transforms and scaling. Network and disk access excluded.",fontsize=9)
    fig.savefig(REPORT/"final_efficiency.png",dpi=150)
    plt.close(fig)


def main():
    c, n = [pd.read_csv(OUT/f"{s}.csv") for s in ("classical", "neural")]
    validate(c, False)
    validate(n, True)
    n["batch_peak_mib"] = n[["prep_peak_mib", "forward_peak_mib"]].max(axis=1)
    runs = pd.concat([c, n], ignore_index=True)
    env = json.loads((OUT/"environment.json").read_text())
    metrics = summarize(runs, env["assumed_watts"])
    accuracy = pd.read_csv(FINAL/"metrics.csv", index_col=["horizon", "model"])
    metrics["mae_mean"] = accuracy.loc[metrics.index, "mae_mean"]
    metrics.to_csv(OUT/"metrics.csv")
    runs.groupby(["horizon","model"])[["p50_ms","p95_ms","train_s","batch_s","batch_peak_mib"]].agg(
        ["min","max"]).to_csv(OUT/"ranges.csv")
    chart(metrics)
    print(metrics[["mae_mean","train_s","p50_ms","p95_ms","batch_s","prep_s",
                   "train_peak_mib","batch_peak_mib","online_1000_scenario_wh"]].round(5).to_string())
    print("Max drift", runs.filter(regex="_diff$").max(), "calls", runs.calls.sum())


if __name__ == "__main__":
    main()
