"""Replay refitted ablation checkpoints and verify the local explanation."""
import torch
import pandas as pd
import numpy as np
from phase5 import OUT, LABELS, prepare, Predictor, infer
from baseline import cesnet
from compare import split_windows
from explain_prediction import explain


def main():
    torch.set_num_threads(3)
    _, val=split_windows(cesnet())
    bands=prepare(val,"haar")
    last=torch.tensor(val.lag_15.values,dtype=torch.float32)
    for seed in range(41,46):
        for k,label in enumerate(LABELS["haar"]):
            key=f"haar_gru_without_{label}_{seed}"
            state=torch.load(OUT/f"{key}.pt",weights_only=True,map_location="cpu")
            assert state["removed"]==k and state["seed"]==seed
            model=Predictor("gru",3)
            model.load_state_dict(state["weights"])
            x=(bands-state["mean"])/state["std"]
            x[:,:,k]=0
            pred=infer(model,x,last,state["scale"])
            saved=pd.read_csv(OUT/f"{key}.csv",index_col=0,parse_dates=[0])
            if not saved.index.equals(val.index):
                raise ValueError("Wrong validation targets")
            np.testing.assert_allclose(pred,saved[key],atol=.005,rtol=0)
    local=explain(val.iloc[0,:-1].values)
    expected=pd.read_csv(OUT/"local_explanation.csv").iloc[0].forecast
    np.testing.assert_allclose(local["forecast_mbps"],expected,atol=.005)
    print("All 15 refitted checkpoints and the local SHAP explanation verified")


if __name__=="__main__":
    main()
