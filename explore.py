"""Training-only CESNET exploration and preparation for direct forecasting."""
from pathlib import Path
import pandas as pd
from baseline import boundaries, cesnet


def gaps(y):
    missing = y.isna()
    times = y.index.to_series()[missing]
    return times.groupby((~missing).cumsum()).agg(
        start="min", end="max", minutes="size").reset_index(drop=True)


def windows(y, history=60, horizon=15):
    """Return complete lookbacks and targets indexed by target timestamp."""
    if history < 1 or horizon < 1 or not y.index.equals(
            pd.date_range(y.index[0], periods=len(y), freq="min")):
        raise ValueError("Expected positive lengths and a regular minute grid")
    x = {f"lag_{k}": y.shift(k) for k in range(horizon+history-1, horizon-1, -1)}
    return pd.DataFrame({**x, "target": y}).dropna()


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as dates
    out = Path("reports/cesnet")
    out.mkdir(parents=True, exist_ok=True)
    full = cesnet()
    cut, _ = boundaries(len(full))
    y = full.iloc[:cut]
    holes = gaps(y)
    stats = y.describe(percentiles=[.01, .5, .95, .99])
    lags = [1, 15, 60, 360, 720, 1440, 2880, 10080]
    ac = pd.Series({k: y.autocorr(k) for k in lags}, name="correlation")
    profile = (y / 1000).groupby([y.index.dayofweek < 5, y.index.hour]).median().unstack(0)
    profile.columns = ["Weekend", "Weekday"]
    holes.to_csv(out/"gaps.csv", index=False)
    stats.to_csv(out/"training_mbps.csv")
    ac.to_csv(out/"lags.csv", index_label="minutes")
    profile.to_csv(out/"hourly_gbps.csv", index_label="hour")
    print(y.index[[0,-1]], len(y), len(windows(y)), holes.head(10), stats, ac, profile.idxmax(), sep="\n")
    print(len(holes), holes.minutes.sum(), profile.max())
    fig, (top, bottom) = plt.subplots(2, figsize=(10, 6), layout="constrained")
    hourly = y.resample("h").median()/1000
    top.plot(hourly.index, hourly, color="#195287", lw=1)
    for gap in holes.itertuples():
        top.axvline(gap.start, color="#c35a23", alpha=.6, ls=":")
    top.xaxis.set_major_formatter(dates.DateFormatter("%d %b"))
    top.set_title("CESNET training traffic   /   Hourly medians · dotted lines mark gap starts", loc="left")
    for col, color in zip(["Weekday","Weekend"], ["#195287","#008573"]):
        bottom.plot(profile.index, profile[col], label=col, color=color, lw=2.5)
    bottom.set_title("Median traffic by hour of day", loc="left")
    bottom.set_xticks([0,4,8,12,16,20,23])
    bottom.set_xlabel("Hour as recorded in the dataset")
    bottom.legend(frameon=False)
    for ax in [top,bottom]:
        ax.set_ylabel("Gbps")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"traffic.png", dpi=125)


if __name__ == "__main__":
    main()
