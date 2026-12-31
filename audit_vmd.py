"""Compare the legacy fixed-budget transform with published vmdpy on training windows."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(".packages").resolve()))
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from vmdpy import VMD
from baseline import cesnet
from compare import split_windows
from decomposition import vmd

OUT=Path("experiments/cesnet/vmd_audit")


def matched_rmse(a,b):
    cost=((a[:,:,None]-b[:,None,:])**2).mean(0)
    i,j=linear_sum_assignment(cost)
    return float(np.sqrt(cost[i,j].mean()))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train,_=split_windows(cesnet())
    positions=np.linspace(0,len(train)-1,128,dtype=int)
    x=train.iloc[positions,:-1].values
    legacy={n:vmd(x,sweeps=n) for n in [25,100,500]}
    rows=[]
    for i,window in enumerate(x):
        # Input scaling makes the reference stopping tolerance comparable across windows.
        scale=np.sqrt(np.mean(window**2))
        bands,_,omega=VMD(window/scale,2000,0,3,True,1,1e-7)
        ref=bands.T*scale
        strict,_,_=VMD(window/scale,2000,0,3,True,1,1e-10)
        for n in legacy:
            a=legacy[n][i]
            rows.append(dict(target_time=str(train.index[positions[i]]),sweeps=n,
                versus_reference_rmse=matched_rmse(a,ref),
                versus_strict_reference_rmse=matched_rmse(a,strict.T*scale),
                reconstruction_rmse=np.sqrt(np.mean((a.sum(1)-window)**2)),
                change_from_500_rmse=matched_rmse(a,legacy[500][i]),
                reference_reconstruction_rmse=np.sqrt(np.mean((ref.sum(1)-window)**2)),
                reference_tolerance_change_rmse=matched_rmse(ref,strict.T*scale),
                reference_iterations=len(omega)))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/"windows.csv",index=False)
    summary=table.groupby("sweeps").mean(numeric_only=True)
    summary.to_csv(OUT/"summary.csv")
    (OUT/"protocol.json").write_text(json.dumps(dict(reference="vmdpy 0.2",
        sample="128 uniformly spaced complete training windows",alpha=2000,tau=0,
        modes=3,dc=True,init=1,relative_input="divide by window RMS",
        reference_tol=1e-7,strict_tol=1e-10,existing_checkpoints="unchanged"),indent=2))
    print(summary.to_string(),flush=True)


if __name__=="__main__":
    main()
