"""Training-only reference checks before fitting revised forecasting models."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(".packages").resolve()))
import numpy as np
import pandas as pd
from vmdpy import VMD
from revised_vmd import decompose
from baseline import cesnet
from compare import split_windows
from audit_vmd import matched_rmse

OUT = Path("experiments/cesnet/revised_vmd_15min")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train,_ = split_windows(cesnet())
    x = train.iloc[np.linspace(0,len(train)-1,128,dtype=int),:-1].values
    bands,info = decompose(x)
    rows=[]
    for i,window in enumerate(x):
        scale=np.sqrt(np.mean(window**2))
        reference,_,omega=VMD(window/scale,2000,0,3,True,1,1e-12)
        rows.append(dict(iterations=info["iterations"][i],converged=info["converged"][i],
            reference_iterations=len(omega),matched_rmse_mbps=matched_rmse(bands[i],reference.T*scale),
            reconstruction_rmse_mbps=np.sqrt(np.mean((bands[i].sum(1)-window)**2))))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"reference_check.csv",index=False)
    # The reference has its own 499-update cap. Record near-cap windows separately.
    print(result.describe().to_string(), "All converged:",info["converged"].all(),flush=True)


if __name__=="__main__":
    main()
