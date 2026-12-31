"""Summaries for the versioned convergence-controlled VMD experiment."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from revised_vmd_experiment import OUT


def main():
    runs=pd.read_csv(OUT/"comparison_runs.csv")
    if len(runs)!=40 or runs.groupby(["method","model"]).size().ne(5).any():
        raise ValueError("Incomplete comparison")
    for split in ["train","validation"]:
        diag=pd.read_csv(OUT/f"{split}_convergence.csv")
        if not diag.converged.all():
            raise ValueError("Unconverged windows")
        print(split,len(diag),diag.iterations.describe().to_dict())
    ablation=pd.read_csv(OUT/"ablation_runs.csv")
    ablation.groupby(["model","removed"]).agg(delta_mae=("delta_mae","mean"),
        delta_sd=("delta_mae","std"),worse_seeds=("delta_mae",lambda a:(a>0).sum())).to_csv(OUT/"ablation_summary.csv")
    pd.read_csv(OUT/"latency.csv").groupby("model")[["p50_ms","p95_ms","mean_ms"]].median().to_csv(OUT/"latency_summary.csv")
    fig,ax=plt.subplots(figsize=(9.2,5.2))
    fig.subplots_adjust(left=.24,right=.9,bottom=.17,top=.78)
    fig.text(.045,.92,"Does VMD convergence improve the forecast?",fontsize=16,weight="bold")
    fig.text(.045,.85,"CESNET validation  /  Five seeds, same 60-minute histories and training budget",color="#455466")
    labels=[]
    for row,(kind,method) in enumerate((k,m) for k in ["gru","lstm"] for m in ["haar","revised_vmd","vmd","raw"]):
        values=runs[(runs.method==method)&(runs.model==kind)].mae
        label={"haar":"Haar","revised_vmd":"Revised VMD","vmd":"Legacy VMD","raw":"Raw"}[method]
        labels.append(label+" "+kind.upper())
        color="#007868" if method=="revised_vmd" else "#195387" if method=="haar" else "#8a929a"
        ax.plot([values.min(),values.max()],[row,row],color=color,alpha=.5)
        ax.scatter(values,[row]*5,color=color,alpha=.5,s=28)
        ax.scatter(values.mean(),row,color=color,marker="D",s=60)
        ax.text(1.015,row,f"{values.mean():.2f}",transform=ax.get_yaxis_transform(),va="center",fontsize=10)
    ax.set_yticks(range(8),labels)
    ax.set_ylim(-.6,7.6)
    ax.set_xlabel("Mean absolute error (Mbps)   ·   Lower is better")
    ax.grid(axis="x",alpha=.15)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    fig.text(.045,.035,"Dots show individual runs. Diamonds show mean error. Legacy VMD uses 25 updates per window.",fontsize=9)
    fig.savefig("reports/cesnet/revised_vmd.png",dpi=130)
    print(pd.read_csv(OUT/"ablation_summary.csv").to_string(index=False))
    print(pd.read_csv(OUT/"latency_summary.csv").to_string(index=False))


if __name__=="__main__":
    main()
