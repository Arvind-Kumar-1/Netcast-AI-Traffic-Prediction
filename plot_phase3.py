"""Show seed variation, with Phase 2 benchmarks on the same axis."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

root = Path("experiments/cesnet")
runs = pd.read_csv(root/"decomposition_15min/runs.csv")
refs = pd.read_csv(root/"models_15min/metrics.csv", index_col=0)
fig, ax = plt.subplots(figsize=(9, 4.6))
fig.subplots_adjust(left=.19, right=.91, bottom=.16, top=.76)
fig.text(.045, .905, "15-minute network traffic forecasts", fontsize=17, weight="bold")
fig.text(.045, .835, "CESNET validation   /   Five seeds per row. Diamonds and labels show the mean.", color="#455566")
for key, name, color in [("xgboost","XGBoost","#943d1e"), ("ridge","Ridge","#646c77")]:
    value = refs.loc[key,"mae"]
    ax.axvline(value, color=color, ls="--", lw=1)
    ax.text(value, 5.65, f"{name}  {value:.1f}", ha="center", fontsize=9, color=color)
labels = []
for row, (net, method) in enumerate((n,m) for n in ["gru","lstm"] for m in ["vmd","haar","raw"]):
    data = runs[(runs.method==method)&(runs.network==net)].mae
    labels.append(f"{method.title() if method != 'vmd' else 'VMD'} {net.upper()}")
    c = "#135993" if net=="lstm" else "#007864"
    ax.plot([data.min(),data.max()], [row]*2, color=c, alpha=.4)
    ax.scatter(data, [row]*5, color=c, alpha=.48, s=32)
    ax.scatter(data.mean(), row, color=c, marker="D", s=64, edgecolor="white")
    ax.text(1.015, row, f"{data.mean():.1f}", transform=ax.get_yaxis_transform(),
            va="center", color=c, weight="bold")
ax.set_yticks(range(6), labels)
ax.set_ylim(-.5, 5.5)
ax.set_xlabel("Mean absolute error (Mbps)    ·    Lower is better")
ax.grid(axis="x", alpha=.15)
ax.spines[["top","left","right"]].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.savefig("reports/cesnet/phase3.png", dpi=130)
