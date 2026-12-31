"""Replay new checkpoints and summarize all three validation horizons."""
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from neural_horizons import OUT
from baseline import cesnet,scores
from validate_horizons import partitions
from tune_neural import features,forecast
from recurrent import Predictor,SEEDS
from revised_vmd import CONFIG


def main():
    if not (OUT/"complete.json").exists():
        raise ValueError("Experiments incomplete")
    runs=pd.read_csv(OUT/"runs.csv")
    if len(runs)!=60 or runs.groupby(["horizon","method","model"]).size().ne(5).any():
        raise ValueError("Missing fits")
    torch.set_num_threads(3)
    y=cesnet()
    checks=[]
    for h in [5,60]:
        _,val=partitions(y,h)
        base=pd.read_csv(f"experiments/cesnet/horizons/validation_{h}min.csv",index_col=0,parse_dates=[0])
        pd.testing.assert_series_equal(val.target,base.actual,check_names=False)
        for method in ["raw","haar","vmd"]:
            x=features(val,method)
            for kind in ["lstm","gru"]:
                for seed in SEEDS:
                    key=f"{h}min_{method}_{kind}_{seed}"
                    state=torch.load(OUT/f"{key}.pt",map_location="cpu",weights_only=True)
                    if (state["horizon"],state["method"],state["kind"],state["seed"])!=(h,method,kind,seed):
                        raise ValueError("Checkpoint identity mismatch")
                    if method=="vmd" and state["vmd_config"]!=CONFIG:
                        raise ValueError("VMD configuration differs")
                    model=Predictor(kind,1 if method=="raw" else 3)
                    model.load_state_dict(state["weights"])
                    pred=forecast(model,state,x,val)
                    saved=pd.read_csv(OUT/f"{key}.csv",index_col=0,parse_dates=[0])
                    if not saved.index.equals(val.index):
                        raise ValueError("Targets differ")
                    np.testing.assert_allclose(pred,saved[key],rtol=0,atol=.005)
                    actual=scores(val.target.values,pred)
                    expected=runs[(runs.horizon==h)&(runs.method==method)&(runs.model==kind)&(runs.seed==seed)].iloc[0]
                    np.testing.assert_allclose([actual[k] for k in actual],[expected[k] for k in actual],rtol=1e-7,atol=1e-6)
                    checks.append(dict(horizon=h,method=method,model=kind,seed=seed,max_difference_mbps=abs(pred-saved[key]).max()))
    fifteen=pd.read_csv("experiments/cesnet/tuned_neural_15min/runs.csv")
    fifteen["horizon"]=15
    summary=pd.concat([runs,fifteen]).groupby(["horizon","method","model"]).agg(
        mae=("mae","mean"),mae_sd=("mae","std"),rmse=("rmse","mean"),smape_pct=("smape_pct","mean"))
    summary.to_csv(OUT/"metrics.csv")
    pd.DataFrame(checks).to_csv(OUT/"replay_checks.csv",index=False)
    classic=pd.read_csv("experiments/cesnet/horizons/metrics.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,4.8))
    fig.subplots_adjust(left=.08,right=.97,top=.77,bottom=.2,wspace=.26)
    fig.text(.04,.91,"How do neural forecasts hold up over time?",fontsize=16,weight="bold")
    fig.text(.04,.84,"CESNET validation  /  Same 60-minute histories, fixed training budget, five neural seeds",color="#455466")
    for ax,kind in zip(axes,["lstm","gru"]):
        for method,label,color in [("raw","Raw","#8b93a3"),("haar","Haar","#195387"),("vmd","Revised VMD","#007966")]:
            subset=summary.xs((method,kind),level=("method","model")).sort_index()
            ax.plot(subset.index,subset.mae,marker="o",color=color,label=label)
        ref=classic[classic.model=="xgboost"]
        ax.plot(ref.horizon,ref.mae,"--",color="#ab5120",label="Tuned XGBoost")
        ax.set_title(kind.upper(),loc="left",fontsize=12)
        ax.set_xticks([5,15,60])
        ax.set_xlabel("Forecast horizon (minutes)")
        ax.set_ylabel("MAE (Mbps)")
        ax.grid(alpha=.14)
        ax.spines[["top","right"]].set_visible(False)
    axes[1].legend(frameon=False,fontsize=9)
    fig.text(.04,.035,"Neural settings were selected at 15 minutes and transferred to 5 and 60 minutes without horizon-specific retuning.",fontsize=9)
    fig.savefig("reports/cesnet/neural_horizons.png",dpi=130)
    print(summary.to_string(),flush=True)


if __name__=="__main__":
    main()
