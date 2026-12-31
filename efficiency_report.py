"""Summarize timing samples and explicit constant-power scenarios."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

OUT = Path("experiments/cesnet/efficiency_15min")


def summarize(rows, watts):
    expected = {"ridge","arima","xgboost","lstm","gru","haar_lstm","haar_gru","vmd_lstm","vmd_gru"}
    if set(rows.model) != expected or len(rows) != 27 or any(
            set(g.seed) != {41,42,43} for _,g in rows.groupby("model")):
        raise ValueError("Incomplete benchmark")
    if not np.isfinite(rows.drop(columns=["model","parameters"]).values).all():
        raise ValueError("Non-finite measurement")
    if rows.replay_max_diff_mbps.max() > .005:
        raise ValueError("Check forecast drift before comparing")
    summary = rows.groupby("model").median(numeric_only=True).drop(columns="seed")
    summary["mae"] = rows.groupby("model").mae.mean()
    summary["train_scenario_wh"] = summary.train_s*watts/3600
    summary["batch_scenario_wh"] = summary.batch_s*watts/3600
    summary["online_1000_scenario_wh"] = summary.mean_ms*watts/3600
    return summary.sort_values("mae")


def chart(summary, watts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(10,5))
    fig.subplots_adjust(left=.16, right=.96, top=.76, bottom=.19, wspace=.15)
    fig.text(.045,.91,"15-minute forecasts   /   Accuracy and CPU cost", fontsize=16, weight="bold")
    fig.text(.045,.845,"CESNET validation   ·   Three runs per model   ·   Lower is better on both axes", color="#44566a")
    names = [n.replace("_"," ").upper().replace("XGBOOST","XGBoost").replace("RIDGE","Ridge").replace("HAAR","Haar") for n in summary.index]
    y = np.arange(len(summary))
    colors = ["#007965" if n.startswith("haar") else "#ab5120" if n.startswith("vmd") else "#215488" for n in summary.index]
    for ax, col, label in zip(axes,["mae","train_scenario_wh"],["Mean absolute error (Mbps)", "Training energy scenario (Wh, log scale)"]):
        values = summary[col]
        if col != "mae":
            ax.set_xscale("log")
            ax.set_xlim(values.min()*.6, values.max()*6)
        else:
            ax.set_xlim(420, 494)
        ax.set_yticks(y,names if col=="mae" else [""]*len(y))
        ax.set_ylim(len(y)-.5,-.5)
        ax.grid(axis="x",alpha=.18)
        ax.tick_params(axis="y",length=0)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.scatter(values,y,c=colors,s=48)
        for i,v in enumerate(values):
            ax.annotate(f"{v:.1f}" if col=="mae" else f"{v:.3g}",(v,i),xytext=(8,-3),textcoords="offset points",fontsize=9)
        ax.set_xlabel(label)
    fig.text(.045,.025,f"Energy assumes constant {watts:g} W CPU + RAM throughout median training time. No direct power readings.",fontsize=9)
    fig.savefig("reports/cesnet/efficiency.png",dpi=130)


if __name__ == "__main__":
    env = json.loads((OUT/"environment.json").read_text())
    power = env["cpu_w"] + env["ram_w"]
    rows = pd.read_csv(OUT/"runs.csv")
    result = summarize(rows,power)
    result.to_csv(OUT/"metrics.csv")
    rows.groupby("model")[["train_s","batch_s","p50_ms","rss_peak_mib"]].agg(["min","max"]).to_csv(OUT/"ranges.csv")
    chart(result,power)
    print(result.round(5).to_string())
