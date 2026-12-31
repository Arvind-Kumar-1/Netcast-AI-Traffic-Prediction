"""Verify the week forecast files and summarize their published comparisons."""
import numpy as np
import pandas as pd
import hashlib
import json
import platform
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from milan_week import OUT, ORIGIN, WEEK, SOURCE, data


def main():
    paths = ["weekly_naive", "sarima_notebook_grid", "sarima_published_order",
             "decomposed_notebook", "decomposed_causal"]
    paths += [f"{kind}_{protocol}_100epochs" for kind in ("lstm", "gru", "rnn", "cnn")
              for protocol in ("notebook", "causal")]
    published = {"sarima_published_order": (2.911, 12.827),
                 "decomposed_notebook": (2.733, 11.452)}
    forecasts = {}
    actual = data()[ORIGIN:, 4]
    metrics = []
    for name in paths:
        frame = pd.read_csv(OUT / f"{name}.csv")
        np.testing.assert_array_equal(frame.hour, np.arange(ORIGIN, ORIGIN + WEEK))
        np.testing.assert_allclose(frame.actual, actual)
        prediction = frame.prediction.to_numpy()
        assert np.isfinite(prediction).all()
        forecasts[name] = prediction
        mae, mse = published.get(name, (None, None))
        metrics.append(dict(model=name, mae=abs(actual - prediction).mean(),
                            mse=((actual - prediction)**2).mean(), published_mae=mae,
                            published_mse=mse))
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)
    import statsmodels
    import torch
    manifest = {
        "reference_revision": (SOURCE / "revision.txt").read_text().strip(),
        "input_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sorted(SOURCE.glob("*.csv"))},
        "python": platform.python_version(),
        "statsmodels": statsmodels.__version__,
        "torch": str(torch.__version__),
        "forecast_origin_zero_based": ORIGIN,
        "forecast_hours": WEEK,
        "neural_seed": 41,
        "neural_epochs": 100,
    }
    (OUT / "protocol.json").write_text(json.dumps(manifest, indent=2))
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    ax.plot(np.arange(WEEK), actual, color="#223044", lw=1.3, label="Observed")
    for name, label, color in [
        ("sarima_published_order", "SARIMA, published order", "#206299"),
        ("decomposed_causal", "Decomposed SARIMA, first 55 days only", "#bd6226"),
    ]:
        ax.plot(np.arange(WEEK), forecasts[name], lw=1.6, color=color, label=label)
    ax.set(title="Milan cell 1051 · fixed-origin seven-day forecast",
           xlabel="Hours after forecast origin", ylabel="Hourly activity (source units)")
    ax.set_xticks(np.arange(0, WEEK, 24))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    fig.savefig("reports/milan_week.png", dpi=150)


if __name__ == "__main__":
    main()
