"""Versioned revised VMD experiment on the existing 15-minute protocol."""
from pathlib import Path
import json
import platform
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from revised_vmd import CONFIG,decompose
from baseline import cesnet,scores
from compare import split_windows
from recurrent import Predictor,SEEDS
from phase3 import infer

OUT=Path("experiments/cesnet/revised_vmd_15min")


def prepare(rows,split):
    result=np.empty((len(rows),60,3),dtype=np.float32)
    diagnostics=[]
    t=perf_counter()
    for start in range(0,len(rows),512):
        batch=rows.iloc[start:start+512,:-1]
        bands,info=decompose(batch.values)
        result[start:start+len(batch)]=bands
        diagnostics.append(pd.DataFrame(info,index=batch.index))
    elapsed=perf_counter()-t
    diag=pd.concat(diagnostics)
    diag.to_csv(OUT/f"{split}_convergence.csv",index_label="target_time")
    print(split,"preparation seconds",elapsed,"iteration max",diag.iterations.max(),
          "not converged",(~diag.converged).sum(),flush=True)
    if not diag.converged.all():
        raise ValueError(f"{split} contains unconverged windows. Inspect diagnostics before training.")
    return torch.from_numpy(result),elapsed


def main():
    torch.set_num_threads(3)
    OUT.mkdir(parents=True,exist_ok=True)
    train,val=split_windows(cesnet())
    a,train_seconds=prepare(train,"train")
    b,val_seconds=prepare(val,"validation")
    mean,std=a.mean((0,1)),a.std((0,1)).clamp_min(1e-6)
    x,v=(a-mean)/std,(b-mean)/std
    scale=torch.tensor(train.iloc[:,:-1].values,dtype=torch.float32).std()
    target=(torch.tensor(train.target.values,dtype=torch.float32)-
            torch.tensor(train.lag_15.values,dtype=torch.float32))/scale
    last=torch.tensor(val.lag_15.values,dtype=torch.float32)
    protocol=dict(transform=CONFIG,python=platform.python_version(),torch=torch.__version__,
        train_n=len(train),validation_n=len(val),threads=3,seeds=list(SEEDS),epochs=3,
        hidden=12,batch=512,adam_lr=.005,history=60,horizon=15,
        train_transform_s=train_seconds,validation_transform_s=val_seconds)
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2))
    rows=[]
    for seed in SEEDS:
        for kind in ["lstm","gru"]:
            key=f"revised_vmd_{kind}_{seed}"
            torch.manual_seed(seed)
            model=Predictor(kind,3)
            opt=torch.optim.Adam(model.parameters(),lr=.005)
            t=perf_counter()
            for _ in range(3):
                for idx in torch.randperm(len(x)).split(512):
                    opt.zero_grad()
                    loss=torch.nn.functional.mse_loss(model(x[idx]),target[idx])
                    loss.backward()
                    opt.step()
            seconds=perf_counter()-t
            pred=infer(model,v,last,scale)
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite forecast")
            torch.save(dict(weights=model.state_dict(),mean=mean,std=std,scale=scale,
                kind=kind,seed=seed,config=CONFIG),OUT/f"{key}.pt")
            pd.Series(pred.astype(float),index=val.index,name=key).to_csv(
                OUT/f"{key}.csv",index_label="target_time")
            rows.append(dict(model=kind,seed=seed,fit_s=seconds,
                parameters=sum(p.numel() for p in model.parameters()),
                **scores(val.target.values,pred)))
            pd.DataFrame(rows).to_csv(OUT/"runs.csv",index=False)
            print(key,round(seconds,2),rows[-1],flush=True)


if __name__=="__main__":
    main()
