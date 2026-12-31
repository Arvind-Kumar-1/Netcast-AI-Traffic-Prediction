"""Reload tuned checkpoints and compare errors on identical validation targets."""
import json
import hashlib
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tune_neural import OUT,features,forecast
from revised_vmd import CONFIG
from recurrent import Predictor,SEEDS
from compare import split_windows
from baseline import cesnet,scores
from validate_horizons import bootstrap


def main():
    torch.set_num_threads(3)
    if not (OUT/"complete.json").exists():
        raise ValueError("Training is incomplete")
    manifest=json.loads((OUT/"complete.json").read_text())
    if manifest["protocol_sha256"]!=hashlib.sha256((OUT/"protocol.json").read_bytes()).hexdigest():
        raise ValueError("Protocol differs from completion manifest")
    runs=pd.read_csv(OUT/"runs.csv")
    trials=pd.read_csv(OUT/"trials.csv")
    if len(runs)!=30 or len(trials)!=18 or runs.groupby(["method","model"]).size().ne(5).any():
        raise ValueError("Incomplete experimental records")
    _,val=split_windows(cesnet())
    previous=pd.read_csv("experiments/cesnet/revised_vmd_15min/validation.csv",index_col=0,parse_dates=[0])
    pd.testing.assert_series_equal(previous.actual,val.target,check_names=False)
    frame=previous.copy()
    checks,comparisons,intervals=[],[],[]
    for method in ["raw","haar","vmd"]:
        x=features(val,method)
        for kind in ["lstm","gru"]:
            differences=[]
            for seed in SEEDS:
                key=f"{method}_{kind}_{seed}"
                ck=torch.load(OUT/f"{key}.pt",weights_only=True,map_location="cpu")
                if (ck["method"],ck["kind"],ck["seed"])!=(method,kind,seed):
                    raise ValueError("Checkpoint identity mismatch")
                if method=="vmd" and ck["vmd_config"]!=CONFIG:
                    raise ValueError("VMD version differs")
                model=Predictor(kind,1 if method=="raw" else 3)
                model.load_state_dict(ck["weights"])
                pred=forecast(model,ck,x,val)
                saved=pd.read_csv(OUT/f"{key}.csv",index_col=0,parse_dates=[0])
                if not saved.index.equals(val.index):
                    raise ValueError("Target timestamps differ")
                np.testing.assert_allclose(pred,saved[key],atol=.005,rtol=0)
                expected=runs[(runs.method==method)&(runs.model==kind)&(runs.seed==seed)].iloc[0]
                metrics=scores(val.target.values,pred)
                np.testing.assert_allclose([metrics[k] for k in metrics],[expected[k] for k in metrics],rtol=1e-7,atol=1e-6)
                baseline_key=f"{kind}_{seed}" if method=="raw" else f"{'revised_vmd' if method=='vmd' else method}_{kind}_{seed}"
                d=abs(pred-val.target.values)-abs(previous[baseline_key].values-val.target.values)
                d[np.abs(d)<1e-8]=0
                differences.append(d)
                checks.append(dict(method=method,model=kind,seed=seed,
                    maximum_replay_difference_mbps=float(abs(pred-saved[key]).max())))
                comparisons.append(dict(method=method,model=kind,seed=seed,
                    tuned_mae=metrics["mae"],baseline_mae=float(abs(previous[baseline_key]-val.target).mean()),
                    delta_mae=float(d.mean())))
                frame[f"tuned_{key}"]=pred.astype(float)
            difference=np.mean(differences,axis=0)
            for block in [60,360,1440]:
                low,high=bootstrap(difference,block)
                intervals.append(dict(method=method,model=kind,block_minutes=block,
                    delta_mae=float(difference.mean()),lower=low,upper=high))
    summary=runs.groupby(["method","model"]).agg(mae=("mae","mean"),mae_sd=("mae","std"),
        rmse=("rmse","mean"),smape_pct=("smape_pct","mean"),learning_rate=("learning_rate","first"))
    summary.to_csv(OUT/"metrics.csv")
    pd.DataFrame(checks).to_csv(OUT/"replay_checks.csv",index=False)
    pd.DataFrame(comparisons).to_csv(OUT/"comparison.csv",index=False)
    pd.DataFrame(intervals).to_csv(OUT/"paired_intervals.csv",index=False)
    frame.to_csv(OUT/"validation.csv",index_label="target_time")
    fig,ax=plt.subplots(figsize=(9,4.8))
    fig.subplots_adjust(left=.24,right=.91,top=.77,bottom=.19)
    fig.text(.04,.91,"Neural models after training-only tuning",fontsize=16,weight="bold")
    fig.text(.04,.84,"CESNET validation  /  Three learning rates, fixed three-epoch budget, five final seeds",color="#455466")
    labels=[]
    for i,(method,kind) in enumerate(summary.sort_values("mae").index):
        selected=runs[(runs.method==method)&(runs.model==kind)].mae
        labels.append({"raw":"Raw","haar":"Haar","vmd":"Revised VMD"}[method]+" "+kind.upper())
        ax.scatter(selected,[i]*5,color="#007b69",alpha=.5,s=26)
        ax.scatter(selected.mean(),i,color="#007b69",marker="D",s=60)
        baseline=pd.DataFrame(comparisons)
        b=baseline[(baseline.method==method)&(baseline.model==kind)].baseline_mae.mean()
        ax.scatter(b,i,marker="|",s=220,color="#838b9a",linewidths=2)
        ax.text(1.015,i,f"{selected.mean():.2f}",transform=ax.get_yaxis_transform(),va="center",fontsize=10)
    ax.set_yticks(range(6),labels)
    ax.set_xlabel("Mean absolute error (Mbps)   ·   Lower is better")
    ax.grid(axis="x",alpha=.15)
    ax.spines[["top","left","right"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    fig.text(.04,.035,"Dots show tuned runs, diamonds show tuned means, and grey marks show the previous five-seed mean.",fontsize=9)
    fig.savefig("reports/cesnet/neural_tuning.png",dpi=130)
    print(summary.to_string(),pd.DataFrame(intervals).to_string(),sep="\n")


if __name__=="__main__":
    main()
