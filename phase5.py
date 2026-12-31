"""Validation explanations. Frozen perturbations and refitted ablations are distinct."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(".packages").resolve()))
import json
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from baseline import cesnet, scores
from compare import split_windows
from phase3 import OUT as MODELS, BASE, SEEDS, prepare, infer, Predictor
from evaluate_phase3 import reload_model

OUT = Path("experiments/cesnet/explainability_15min")
LABELS = {"haar": ["A2", "D2", "D1"], "vmd": ["mode_low", "mode_middle", "mode_high"]}


def tree_shap(train, val, reference):
    model = xgb.Booster(params={"nthread": 3})
    model.load_model(BASE/"xgboost.json")
    x = val.drop(columns="target")
    dm = xgb.DMatrix(x)
    contributions = model.predict(dm, pred_contribs=True, approx_contribs=False)
    change = model.predict(dm)
    np.testing.assert_allclose(contributions.sum(1), change, atol=.02, rtol=1e-5)
    np.testing.assert_allclose(change+x.lag_15, reference.xgboost, atol=.005)
    table = pd.DataFrame(contributions, index=val.index, columns=[*x.columns,"tree_bias"])
    table["persistence"] = x.lag_15
    table["forecast"] = reference.xgboost
    table.to_csv(OUT/"shap_values.csv", index_label="target_time")
    importance = pd.Series(np.abs(contributions[:, :-1]).mean(0), index=x.columns,
                           name="mean_abs_shap_mbps").sort_values(ascending=False)
    importance.to_csv(OUT/"shap_importance.csv", index_label="feature")
    # Select the first target for a reproducible local explanation.
    table.iloc[:1].to_csv(OUT/"local_explanation.csv", index_label="target_time")
    return contributions[:, :-1]


def regimes(train, val):
    low, high = train.lag_15.quantile([.25,.75])
    group = pd.Series(np.where(val.lag_15 <= low, "low",
                     np.where(val.lag_15 >= high, "high", "middle")), index=val.index)
    (OUT/"thresholds.json").write_text(json.dumps(dict(low_mbps=low, high_mbps=high,
        basis="training last observed Mbps, thresholds applied at validation origin"), indent=2))
    return group


def refit_mask(train, val, a, b, mean, std, scale, component, seed):
    torch.manual_seed(seed)
    model = Predictor("gru", 3)
    opt = torch.optim.Adam(model.parameters(), lr=.005)
    x, v = (a-mean)/std, (b-mean)/std
    x[:, :, component] = 0
    v[:, :, component] = 0
    target = (torch.tensor(train.target.values, dtype=torch.float32)-
              torch.tensor(train.lag_15.values, dtype=torch.float32))/scale
    for _ in range(3):
        for idx in torch.randperm(len(x)).split(512):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x[idx]), target[idx])
            loss.backward()
            opt.step()
    pred = infer(model,v,torch.tensor(val.lag_15.values,dtype=torch.float32),scale)
    key = f"haar_gru_without_{LABELS['haar'][component]}_{seed}"
    torch.save(dict(weights=model.state_dict(), mean=mean, std=std, scale=scale,
                    removed=component, seed=seed), OUT/f"{key}.pt")
    pd.Series(pred,index=val.index,name=key).to_csv(OUT/f"{key}.csv",index_label="target_time")
    return pred


def main():
    torch.set_num_threads(3)
    OUT.mkdir(parents=True,exist_ok=True)
    train, val = split_windows(cesnet())
    reference = pd.read_csv(MODELS/"validation.csv",index_col=0,parse_dates=[0])
    pd.testing.assert_series_equal(reference.actual,val.target,check_names=False)
    group = regimes(train,val)
    phi = tree_shap(train,val,reference)
    pd.DataFrame({g: np.abs(phi[group==g]).mean(0) for g in group.unique()},
                 index=val.columns[:-1]).to_csv(OUT/"shap_by_regime.csv",index_label="feature")
    regime_rows = []
    for name in reference.drop(columns=["actual","origin"]):
        for g in ["low","middle","high"]:
            idx = group==g
            regime_rows.append(dict(model=name,regime=g,n=idx.sum(),
                **scores(val.target[idx].values,reference.loc[idx,name].values)))
    pd.DataFrame(regime_rows).to_csv(OUT/"regime_runs.csv",index=False)
    group.rename("regime").to_csv(OUT/"regimes.csv",index_label="target_time")
    rows, spectral = [], []
    for method in ["haar","vmd"]:
        b = prepare(val,method)
        # Center bands before estimating spectral centroids to separate DC level.
        data = b.numpy().astype(float)
        power = abs(np.fft.rfft(data-data.mean(1,keepdims=True),axis=1))**2
        f = np.fft.rfftfreq(60)
        for k,label in enumerate(LABELS[method]):
            spectral.append(dict(method=method,component=label,
                rms_mbps=np.sqrt(np.mean(data[:,:,k]**2)),
                spectral_centroid_cycles_per_minute=(power[:,:,k]*f).sum()/power[:,:,k].sum()))
        pd.DataFrame(data[0],columns=LABELS[method]).to_csv(OUT/f"{method}_example.csv",index_label="history_index")
        for kind in ["lstm","gru"]:
            for seed in SEEDS:
                key = f"{method}_{kind}_{seed}"
                model,state = reload_model(key)
                v = (b-state["mean"])/state["std"]
                last = torch.tensor(val.lag_15.values,dtype=torch.float32)
                baseline = infer(model,v,last,state["scale"])
                np.testing.assert_allclose(baseline,reference[key],atol=.005,rtol=0)
                base_mae = abs(baseline-val.target.values).mean()
                for k,label in enumerate(LABELS[method]):
                    masked = v.clone()
                    masked[:,:,k] = 0
                    pred = infer(model,masked,last,state["scale"])
                    rows.append(dict(method=method,network=kind,seed=seed,component=label,
                        experiment="frozen_mean_replacement",baseline_mae=base_mae,
                        delta_mae=abs(pred-val.target.values).mean()-base_mae,
                        **scores(val.target.values,pred)))
        print(method,"frozen ablations completed",flush=True)
        if method == "haar":
            a = prepare(train,method)
            mean,std = a.mean((0,1)),a.std((0,1)).clamp_min(1e-6)
            scale = torch.tensor(train.iloc[:,:-1].values,dtype=torch.float32).std()
            for seed in SEEDS:
                base_mae = abs(reference[f"haar_gru_{seed}"]-val.target).mean()
                for k,label in enumerate(LABELS[method]):
                    pred = refit_mask(train,val,a,b,mean,std,scale,k,seed)
                    rows.append(dict(method=method,network="gru",seed=seed,component=label,
                        experiment="refitted_mean_replacement",baseline_mae=base_mae,
                        delta_mae=abs(pred-val.target.values).mean()-base_mae,
                        **scores(val.target.values,pred)))
                    pd.DataFrame(rows).to_csv(OUT/"ablation_runs.csv",index=False)
                    print(seed,label,"refitted",flush=True)
    pd.DataFrame(rows).to_csv(OUT/"ablation_runs.csv",index=False)
    pd.DataFrame(spectral).to_csv(OUT/"spectral.csv",index=False)
    print("Explainability outputs saved",flush=True)


if __name__ == "__main__":
    main()
