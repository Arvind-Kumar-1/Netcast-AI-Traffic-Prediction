"""Compare frozen XGBoost attributions on a common observation-age axis."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("experiments/cesnet/final_shap")


def main():
    importance = pd.read_csv(ROOT/"importance.csv")
    local = pd.read_csv(ROOT/"local.csv", parse_dates=["origin", "observed_at"])
    local["age"] = (local.origin-local.observed_at).dt.total_seconds()/60
    pivot = local.pivot(index="age", columns="horizon", values="reading_mbps")
    if pivot.shape != (60, 3) or pivot.isna().any().any() or not pivot.nunique(axis=1).eq(1).all():
        raise ValueError("Local histories differ")
    fig, axes = plt.subplots(3, 2, figsize=(11, 6.8), sharex=True, sharey="col")
    fig.subplots_adjust(left=.13, right=.97, top=.78, bottom=.17, hspace=.24, wspace=.21)
    fig.text(.04,.92,"Which readings shaped the XGBoost forecast?", weight="bold", fontsize=18)
    fig.text(.04,.864,"CESNET    /    TreeSHAP contributions to the predicted change, in Mbps", color="#435468", fontsize=11)
    axes[0,0].set_title("Mean absolute contribution across test targets",loc="left", fontsize=11)
    axes[0,1].set_title("Signed contribution on 23 Apr 2023 at 08:40",loc="left", fontsize=11)
    for i, h in enumerate((5,15,60)):
        a, b = axes[i]
        g = importance[(importance.horizon == h) & (importance.regime == "all")]
        l = local[local.horizon == h]
        a.bar(g.minutes_before_origin, g.mean_abs_shap_mbps, color="#195b86")
        b.bar(l.age, l.shap_mbps, color=["#007b69" if v>=0 else "#b94828" for v in l.shap_mbps])
        a.set_ylabel(f"{h} min", rotation=0, labelpad=33, va="center", weight="bold")
        for ax in (a,b):
            ax.axhline(0, color="#45586b", linewidth=.7)
            ax.set_xticks([0,10,20,30,40,50,59])
            ax.set_xlim(-1,60)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9)
            ax.grid(axis="y", alpha=.15)
            if i==2:
                ax.set_xlabel("Minutes before forecast origin", labelpad=8)
    fig.text(.04,.035,"At age 0 the latest reading also provides the separate persistence baseline. Green raises the forecast and orange lowers it.",fontsize=9)
    fig.savefig("reports/cesnet/final_shap.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
