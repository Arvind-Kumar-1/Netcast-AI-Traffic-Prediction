"""Plot recorded validation metrics without touching the held-out test."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    root=Path("experiments/cesnet")
    metrics=pd.read_csv(root/"horizons/metrics.csv")
    audit=pd.read_csv(root/"vmd_audit/summary.csv",index_col=0)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.8))
    fig.subplots_adjust(left=.08,right=.97,top=.77,bottom=.2,wspace=.4)
    fig.text(.04,.91,"Forecast horizons and VMD verification",fontsize=17,weight="bold")
    fig.text(.04,.84,"CESNET validation forecasts and a separate audit of 128 training windows",color="#455466")
    for model,c in [("persistence","#757d86"),("ridge","#195387"),("xgboost","#007966")]:
        m=metrics[metrics.model==model]
        axes[0].plot(m.horizon,m.mae,marker="o",label=model.title(),color=c)
    axes[0].set_xticks([5,15,60])
    axes[0].set_xlabel("Forecast horizon (minutes)")
    axes[0].set_ylabel("Validation MAE (Mbps)")
    axes[0].legend(frameon=False)
    axes[1].plot(audit.index,audit.versus_strict_reference_rmse,marker="o",color="#aa5121")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xticks([25,100,500],["25","100","500"])
    axes[1].set_xlabel("Custom VMD update sweeps")
    axes[1].set_ylabel("Mean matched-mode RMSE vs reference (Mbps)")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.14)
    fig.text(.04,.025,"Reference uses vmdpy 0.2 with RMS-scaled inputs and tolerance 1e-10. Lower values are better.",fontsize=9)
    fig.savefig("reports/cesnet/validation.png",dpi=130)

if __name__=="__main__":
    main()
