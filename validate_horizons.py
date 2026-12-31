"""Training-only tuning and validation comparisons at three forecast horizons."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(".packages").resolve()))
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from baseline import cesnet,boundaries,scores,forecasts
from explore import windows

OUT=Path("experiments/cesnet/horizons")
CANDIDATES=[dict(depth=3,rounds=120),dict(depth=5,rounds=120),dict(depth=5,rounds=240)]


def partitions(y,h):
    cut,stop=boundaries(len(y))
    data=windows(y.iloc[:stop],horizon=h)
    train=data.loc[data.index<=y.index[cut-h]]
    val=data.loc[data.index>=y.index[cut]]
    return train,val


def fit_xgb(rows,p):
    x=rows.iloc[:,:-1]
    latest=x.iloc[:,-1]
    dm=xgb.DMatrix(x,label=rows.target-latest,nthread=3)
    return xgb.train(dict(objective="reg:squarederror",tree_method="hist",
        max_depth=p["depth"],eta=.08,nthread=3,seed=41),dm,p["rounds"])


def tune(train,h):
    # Use the last 20% of fitting rows as a forward inner validation period.
    inner_start=train.index[int(len(train)*.8)]
    fit=train.loc[train.index<=inner_start-pd.Timedelta(minutes=h)]
    valid=train.loc[train.index>=inner_start]
    trials=[]
    for p in CANDIDATES:
        model=fit_xgb(fit,p)
        pred=model.predict(xgb.DMatrix(valid.iloc[:,:-1]))+valid.iloc[:,-2].values
        trials.append(dict(**p,mae=abs(pred-valid.target).mean(),fit_n=len(fit),
                           validation_n=len(valid),fit_end=str(fit.index[-1]),
                           first_origin=str(inner_start-pd.Timedelta(minutes=h))))
    best=min(trials,key=lambda t:t["mae"])
    return dict(depth=best["depth"],rounds=best["rounds"]),trials


def bootstrap(difference,block,draws=2000):
    """Circular moving-block bootstrap of paired target errors."""
    d=np.asarray(difference,dtype=float)
    if d.ndim!=1 or len(d)==0 or not np.isfinite(d).all() or not 1<=block<=len(d):
        raise ValueError("Invalid paired error series or block length")
    n=len(d)
    doubled=np.concatenate([d,d])
    prefix=np.concatenate([[0.],np.cumsum(doubled)])
    rng=np.random.default_rng(41)
    k,tail=divmod(n,block)
    means=[]
    for _ in range(draws):
        starts=rng.integers(0,n,k+(tail>0))
        total=(prefix[starts[:k]+block]-prefix[starts[:k]]).sum()
        if tail:
            total+=prefix[starts[-1]+tail]-prefix[starts[-1]]
        means.append(total/n)
    return np.quantile(means,[.025,.975])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    y=cesnet()
    metrics,trials,intervals=[],[],[]
    for h in [5,15,60]:
        train,val=partitions(y,h)
        p,trial=tune(train,h)
        trials.extend(dict(horizon=h,**t) for t in trial)
        model=fit_xgb(train,p)
        x=train.iloc[:,:-1]
        mean,std=x.mean(),x.std().replace(0,1)
        z=((x-mean)/std).values
        center=train.target.mean()
        w=np.linalg.solve(z.T@z+np.eye(60),z.T@(train.target.values-center))
        frame=forecasts(y,h).loc[val.index].copy()
        frame["ridge"]=((val.iloc[:,:-1]-mean)/std)@w+center
        frame["xgboost"]=model.predict(xgb.DMatrix(val.iloc[:,:-1]))+val.iloc[:,-2].values
        if not np.isfinite(frame.drop(columns="origin").values).all():
            raise ValueError("Missing comparison targets")
        model.save_model(OUT/f"xgboost_{h}min.json")
        frame.to_csv(OUT/f"validation_{h}min.csv",index_label="target_time")
        for name in ["persistence","daily","ridge","xgboost"]:
            metrics.append(dict(horizon=h,model=name,n=len(frame),
                **scores(frame.actual.values,frame[name].values)))
        for reference in ["persistence","ridge"]:
            diff=abs(frame.xgboost-frame.actual)-abs(frame[reference]-frame.actual)
            for block in [60,360,1440]:
                low,high=bootstrap(diff,block)
                intervals.append(dict(horizon=h,comparison=f"xgboost minus {reference}",
                    block_minutes=block,delta_mae=diff.mean(),lower=low,upper=high))
        print(h,p,[m for m in metrics if m["horizon"]==h],flush=True)
    pd.DataFrame(metrics).to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(trials).to_csv(OUT/"tuning.csv",index=False)
    pd.DataFrame(intervals).to_csv(OUT/"paired_intervals.csv",index=False)
    (OUT/"protocol.json").write_text(json.dumps(dict(horizons=[5,15,60],history=60,
        candidates=CANDIDATES,seed=41,bootstrap_draws=2000,
        bootstrap="circular moving blocks, percentile intervals",test_scored=False),indent=2))


if __name__=="__main__":
    main()
