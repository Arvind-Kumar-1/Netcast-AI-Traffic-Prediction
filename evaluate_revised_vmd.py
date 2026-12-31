"""Replay revised checkpoints, compare versions and refresh frozen ablations."""
import json
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from revised_vmd import decompose,CONFIG
from revised_vmd_experiment import OUT,prepare
from baseline import cesnet,scores
from compare import split_windows
from recurrent import Predictor,SEEDS
from phase3 import OUT as OLD,infer
from validate_horizons import bootstrap


def load(kind,seed):
    state=torch.load(OUT/f"revised_vmd_{kind}_{seed}.pt",weights_only=True,map_location="cpu")
    if state["config"]!=CONFIG or state["kind"]!=kind or state["seed"]!=seed:
        raise ValueError("Checkpoint configuration mismatch")
    model=Predictor(kind,3)
    model.load_state_dict(state["weights"])
    model.eval()
    return model,state


def direct(history,model,state):
    values=np.asarray(history,dtype=float)
    if values.ndim!=2 or values.shape[1]!=60 or (values<0).any():
        raise ValueError("Expected nonnegative 60-minute windows")
    bands,diag=decompose(values)
    if not diag["converged"].all():
        raise ValueError("VMD iteration cap reached")
    x=(torch.tensor(bands,dtype=torch.float32)-state["mean"])/state["std"]
    return infer(model,x,torch.tensor(values[:,-1],dtype=torch.float32),state["scale"])


def predict(history,kind="gru",seed=41):
    if kind not in ["lstm","gru"] or seed not in SEEDS:
        raise ValueError("Unknown model")
    x=np.asarray(history,dtype=float)
    if x.shape!=(60,):
        raise ValueError("Expected one 60-minute window")
    model,state=load(kind,seed)
    return float(direct(x[None],model,state)[0])


def main():
    torch.set_num_threads(3)
    _,val=split_windows(cesnet())
    reference=pd.read_csv(OLD/"validation.csv",index_col=0,parse_dates=[0])
    pd.testing.assert_series_equal(reference.actual,val.target,check_names=False)
    b,_=prepare(val,"replay_validation")
    recon=b.double().sum(2).numpy()-val.iloc[:,:-1].values
    last=torch.tensor(val.lag_15.values,dtype=torch.float32)
    frame=reference.copy()
    ablations,latencies,checks,intervals=[],[],[],[]
    for kind in ["lstm","gru"]:
        for seed in SEEDS:
            key=f"revised_vmd_{kind}_{seed}"
            model,state=load(kind,seed)
            x=(b-state["mean"])/state["std"]
            pred=infer(model,x,last,state["scale"])
            saved=pd.read_csv(OUT/f"{key}.csv",index_col=0,parse_dates=[0])
            if not saved.index.equals(val.index):
                raise ValueError("Misaligned targets")
            np.testing.assert_allclose(pred,saved[key],atol=.005,rtol=0)
            frame[key]=pred.astype(float)
            check=direct(val.iloc[[0],:-1].values,model,state)[0]
            np.testing.assert_allclose(check,pred[0],atol=.005,rtol=0)
            checks.append(dict(model=kind,seed=seed,replay_max_diff_mbps=abs(pred-saved[key]).max(),
                               single_window_diff_mbps=abs(check-pred[0])))
            for k,name in enumerate(["low","middle","high"]):
                mask=x.clone()
                mask[:,:,k]=0
                altered=infer(model,mask,last,state["scale"])
                ablations.append(dict(model=kind,seed=seed,removed=name,
                    delta_mae=abs(altered-val.target.values).mean()-abs(pred-val.target.values).mean(),
                    **scores(val.target.values,altered)))
            if seed==41:
                raw=val.iloc[:,:-1].values
                for _ in range(20):
                    direct(raw[:1],model,state)
                for repeat in range(3):
                    elapsed=[]
                    for i in np.linspace(0,len(raw)-1,128,dtype=int):
                        t=perf_counter()
                        direct(raw[i:i+1],model,state)
                        elapsed.append((perf_counter()-t)*1000)
                    latencies.append(dict(model=kind,repeat=repeat,
                        p50_ms=np.median(elapsed),p95_ms=np.percentile(elapsed,95),
                        mean_ms=np.mean(elapsed),n=128))
        # Average the five per-seed absolute errors, rather than averaging forecasts.
        revised=np.column_stack([abs(frame[f"revised_vmd_{kind}_{s}"]-frame.actual) for s in SEEDS]).mean(1)
        old=np.column_stack([abs(frame[f"vmd_{kind}_{s}"]-frame.actual) for s in SEEDS]).mean(1)
        for block in [60,360,1440]:
            low,high=bootstrap(revised-old,block)
            intervals.append(dict(model=kind,block_minutes=block,
                delta_mae=np.mean(revised-old),lower=low,upper=high))
    rows=[]
    for method in ["raw","haar","vmd","revised_vmd"]:
        for kind in ["lstm","gru"]:
            for s in SEEDS:
                key=f"{kind}_{s}" if method=="raw" else f"{method}_{kind}_{s}"
                rows.append(dict(method=method,model=kind,seed=s,
                    **scores(frame.actual.values,frame[key].values)))
    runs=pd.DataFrame(rows)
    runs.to_csv(OUT/"comparison_runs.csv",index=False)
    summary=runs.groupby(["method","model"]).agg(mae=("mae","mean"),mae_sd=("mae","std"),
        rmse=("rmse","mean"),smape_pct=("smape_pct","mean"))
    summary.to_csv(OUT/"metrics.csv")
    pd.DataFrame(checks).to_csv(OUT/"replay_checks.csv",index=False)
    pd.DataFrame(ablations).to_csv(OUT/"ablation_runs.csv",index=False)
    pd.DataFrame(latencies).to_csv(OUT/"latency.csv",index=False)
    pd.DataFrame(intervals).to_csv(OUT/"paired_intervals.csv",index=False)
    (OUT/"reconstruction.json").write_text(json.dumps(dict(
        mae_mbps=abs(recon).mean(),rmse_mbps=np.sqrt(np.mean(recon**2))),indent=2))
    frame.to_csv(OUT/"validation.csv",index_label="target_time")
    print(summary.to_string(),pd.DataFrame(intervals).to_string(),sep="\n")


if __name__=="__main__":
    main()
