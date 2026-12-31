"""Create publication figures and summaries from recorded explanations."""
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase5 import OUT, LABELS


def aggregate(rows):
    return rows.groupby(["experiment","method","network","component"]).agg(
        delta_mae=("delta_mae","mean"), delta_sd=("delta_mae","std"),
        mae=("mae","mean"), positive_seeds=("delta_mae",lambda d:(d>0).sum()),
        runs=("seed","size"))


def main():
    rows = pd.read_csv(OUT/"ablation_runs.csv")
    if len(rows)!=75 or rows.groupby(["experiment","method","network","component"]).size().ne(5).any():
        raise ValueError("Incomplete ablation experiments")
    if not np.isfinite(rows[["mae","rmse","smape_pct","delta_mae"]].values).all():
        raise ValueError("Non-finite ablation metrics")
    summary=aggregate(rows)
    summary.to_csv(OUT/"ablation_summary.csv")
    regime=pd.read_csv(OUT/"regime_runs.csv")
    regime["family"]=regime.model.str.replace(r"_4[1-5]$","",regex=True)
    reg=regime.groupby(["family","regime"]).agg(mae=("mae","mean"),rmse=("rmse","mean"),n=("n","first"))
    reg.to_csv(OUT/"regime_summary.csv")
    shap=pd.read_csv(OUT/"shap_importance.csv",index_col=0).iloc[:10,0].iloc[::-1]
    fig,axes=plt.subplots(1,2,figsize=(11,5.2))
    fig.subplots_adjust(left=.12,right=.97,top=.76,bottom=.22,wspace=.65)
    fig.text(.04,.91,"What drives the traffic forecast?",fontsize=17,weight="bold")
    fig.text(.04,.84,"CESNET validation  /  XGBoost lag contributions and refitted Haar-GRU ablations",color="#455466")
    axes[0].barh(shap.index.str.replace("lag_",""),shap.values,color="#195387")
    axes[0].set_xlabel("Mean absolute SHAP value (Mbps)")
    axes[0].set_ylabel("Minutes before target")
    s=summary.loc[("refitted_mean_replacement","haar","gru")]
    s=s.reindex(LABELS["haar"])
    axes[1].bar(s.index,s.delta_mae,color="#007968")
    axes[1].errorbar(s.index,s.delta_mae,yerr=s.delta_sd,fmt="none",ecolor="#173c3c",capsize=5)
    axes[1].axhline(0,color="#455466",lw=1)
    axes[1].set_ylabel("Change in MAE after removal (Mbps)")
    axes[1].set_xlabel("Removed Haar band")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x" if ax==axes[0] else "y",alpha=.12)
    fig.text(.04,.04,"SHAP explains the predicted change from the latest reading. Ablation bars average five seeds, with seed SD.",fontsize=9)
    fig.savefig("reports/cesnet/explainability.png",dpi=130)
    print(summary.to_string(),reg.to_string(),sep="\n")


if __name__ == "__main__":
    main()
