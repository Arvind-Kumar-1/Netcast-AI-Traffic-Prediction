"""Training-only selection of learning rates for six neural model families."""
from pathlib import Path
import hashlib
import json
import platform
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from baseline import cesnet,scores
from compare import split_windows
from decomposition import transform
from revised_vmd import decompose,CONFIG
from recurrent import Predictor,SEEDS
from phase3 import infer

OUT=Path("experiments/cesnet/tuned_neural_15min")
RATES=[.001,.003,.005]


def inner_split(rows,horizon=15):
    first_target=rows.index[int(len(rows)*.8)]
    return rows.index<=first_target-pd.Timedelta(minutes=horizon), rows.index>=first_target


def features(rows,method):
    raw=rows.iloc[:,:-1].values
    if method=="raw":
        return torch.tensor(raw,dtype=torch.float32)
    chunks=[]
    for i in range(0,len(raw),512):
        if method=="haar":
            band=transform(raw[i:i+512],"haar")
        else:
            band,diag=decompose(raw[i:i+512])
            if not diag["converged"].all():
                raise ValueError("Unconverged VMD training history")
        chunks.append(band.astype(np.float32))
    return torch.from_numpy(np.concatenate(chunks))


def fit(x,rows,kind,rate,seed):
    torch.manual_seed(seed)
    mean=x.mean((0,1))
    std=x.std((0,1)).clamp_min(1e-6)
    scale=torch.tensor(rows.iloc[:,:-1].values,dtype=torch.float32).std()
    target=(torch.tensor(rows.target.values,dtype=torch.float32)-
        torch.tensor(rows.iloc[:,-2].values,dtype=torch.float32))/scale
    normalized=(x-mean)/std
    model=Predictor(kind,1 if x.ndim==2 else 3)
    opt=torch.optim.Adam(model.parameters(),lr=rate)
    for _ in range(3):
        for idx in torch.randperm(len(x)).split(512):
            opt.zero_grad()
            loss=torch.nn.functional.mse_loss(model(normalized[idx]),target[idx])
            loss.backward()
            opt.step()
    return model,dict(mean=mean,std=std,scale=scale)


def forecast(model,state,x,rows):
    last=torch.tensor(rows.iloc[:,-2].values,dtype=torch.float32)
    return infer(model,(x-state["mean"])/state["std"],last,state["scale"])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"complete.json").unlink(missing_ok=True)
    torch.set_num_threads(3)
    train,val=split_windows(cesnet())
    fit_mask,tuning_mask=inner_split(train)
    fitting,tuning=train.loc[fit_mask],train.loc[tuning_mask]
    protocol=dict(candidates=RATES,selection_seed=41,final_seeds=list(SEEDS),epochs=3,
        hidden=12,batch_size=512,threads=3,history=60,horizon=15,
        inner_fit_end=str(fitting.index[-1]),inner_first_origin=str(tuning.index[0]-pd.Timedelta(minutes=15)),
        inner_fit_n=len(fitting),inner_validation_n=len(tuning),outer_fit_n=len(train),outer_validation_n=len(val),
        python=platform.python_version(),torch=torch.__version__,vmd=CONFIG,
        selection="minimum inner validation MAE, ties use candidate order")
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2))
    trials,selections,runs=[],[],[]
    for method in ["raw","haar","vmd"]:
        t=perf_counter()
        a=features(train,method)
        preparation_s=perf_counter()-t
        selected={}
        # Finish selection for both architectures before examining outer validation scores.
        for kind in ["lstm","gru"]:
            candidates=[]
            for rate in RATES:
                t=perf_counter()
                model,state=fit(a[fit_mask],fitting,kind,rate,41)
                pred=forecast(model,state,a[tuning_mask],tuning)
                row=dict(method=method,model=kind,learning_rate=rate,seed=41,
                    fit_s=perf_counter()-t,**scores(tuning.target.values,pred))
                candidates.append(row)
                trials.append(row)
                pd.DataFrame(trials).to_csv(OUT/"trials.csv",index=False)
                print("TUNE",method,kind,rate,round(row["mae"],3),flush=True)
            best=min(candidates,key=lambda r:r["mae"])
            selected[kind]=best["learning_rate"]
            selections.append(dict(method=method,model=kind,learning_rate=best["learning_rate"],inner_mae=best["mae"]))
            pd.DataFrame(selections).to_csv(OUT/"selections.csv",index=False)
        b=features(val,method)
        for kind in ["lstm","gru"]:
            rate=selected[kind]
            for seed in SEEDS:
                t=perf_counter()
                model,state=fit(a,train,kind,rate,seed)
                fit_s=perf_counter()-t
                pred=forecast(model,state,b,val)
                if not np.isfinite(pred).all():
                    raise ValueError("Non-finite validation prediction")
                key=f"{method}_{kind}_{seed}"
                torch.save(dict(weights=model.state_dict(),**state,kind=kind,method=method,
                    seed=seed,learning_rate=rate,epochs=3,vmd_config=CONFIG if method=="vmd" else None),OUT/f"{key}.pt")
                pd.Series(pred.astype(float),index=val.index,name=key).to_csv(
                    OUT/f"{key}.csv",index_label="target_time")
                runs.append(dict(method=method,model=kind,seed=seed,learning_rate=rate,
                    fit_s=fit_s,preparation_s=preparation_s,**scores(val.target.values,pred)))
                pd.DataFrame(runs).to_csv(OUT/"runs.csv",index=False)
                print("FIT",key,rate,round(runs[-1]["mae"],3),flush=True)
    (OUT/"complete.json").write_text(json.dumps(dict(fits=len(runs),tuning_fits=len(trials),
        protocol_sha256=hashlib.sha256((OUT/"protocol.json").read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    main()
