"""Transfer the selected 15-minute neural configurations to other horizons."""
from pathlib import Path
import json
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from baseline import cesnet,scores
from validate_horizons import partitions
from tune_neural import features,fit,forecast
from revised_vmd import CONFIG
from recurrent import SEEDS

OUT=Path("experiments/cesnet/neural_horizons")


def main():
    torch.set_num_threads(3)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"complete.json").unlink(missing_ok=True)
    selected=pd.read_csv("experiments/cesnet/tuned_neural_15min/selections.csv")
    y=cesnet()
    protocol=dict(horizons=[5,60],history=60,seeds=list(SEEDS),epochs=3,hidden=12,
        batch_size=512,threads=3,vmd=CONFIG,selection="Transfer 15-minute training-selected rates without retuning",
        rates=selected.to_dict("records"),final_test_scored=False)
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2))
    runs=[]
    for h in [5,60]:
        train,val=partitions(y,h)
        for method in ["raw","haar","vmd"]:
            a,b=features(train,method),features(val,method)
            for kind in ["lstm","gru"]:
                rate=float(selected[(selected.method==method)&(selected.model==kind)].learning_rate.iloc[0])
                for seed in SEEDS:
                    t=perf_counter()
                    model,state=fit(a,train,kind,rate,seed)
                    pred=forecast(model,state,b,val)
                    if not np.isfinite(pred).all():
                        raise ValueError("Nonfinite forecast")
                    key=f"{h}min_{method}_{kind}_{seed}"
                    torch.save(dict(weights=model.state_dict(),**state,method=method,kind=kind,
                        seed=seed,horizon=h,learning_rate=rate,vmd_config=CONFIG if method=="vmd" else None),OUT/f"{key}.pt")
                    pd.Series(pred.astype(float),index=val.index,name=key).to_csv(OUT/f"{key}.csv",index_label="target_time")
                    runs.append(dict(horizon=h,method=method,model=kind,seed=seed,learning_rate=rate,
                        fit_and_prediction_s=perf_counter()-t,train_n=len(train),validation_n=len(val),
                        **scores(val.target.values,pred)))
                    pd.DataFrame(runs).to_csv(OUT/"runs.csv",index=False)
                    print(key,round(runs[-1]["mae"],2),flush=True)
    (OUT/"complete.json").write_text(json.dumps(dict(fits=len(runs))))


if __name__=="__main__":
    main()
