"""Exact, signed TreeSHAP for the three frozen CESNET residual models."""
import json
from evaluate_cesnet import verify, test_rows, LOCK_HASH
from freeze_cesnet import OUT as FINAL, TREES, HORIZONS, digest
from validate_horizons import partitions
from baseline import cesnet
import numpy as np
import pandas as pd
import xgboost as xgb

OUT = FINAL.parent / "final_shap"


def explain_rows(model, x, h):
    expected = [f"lag_{i}" for i in range(h+59, h-1, -1)]
    if list(x.columns) != expected or model.feature_names != expected:
        raise ValueError("Feature order or horizon mismatch")
    if x.empty or not np.isfinite(x.values).all() or (x.values < 0).any():
        raise ValueError("Invalid traffic history")
    dm = xgb.DMatrix(x, nthread=3)
    values = model.predict(dm, pred_contribs=True, approx_contribs=False).astype(float)
    change = model.predict(dm).astype(float)
    if values.shape != (len(x), 61) or not np.isfinite(values).all():
        raise ValueError("Unexpected contributions")
    result = pd.DataFrame(values, columns=expected+["tree_bias"], index=x.index)
    result["persistence"] = x.iloc[:, -1]
    result["predicted_change"] = change
    result["forecast"] = result.persistence+change
    return result


def audit(table, reference, h):
    pd.testing.assert_index_equal(table.index, reference.index, check_names=False)
    pd.testing.assert_series_equal(table.origin, reference.origin, check_names=False)
    if not (table.index-table.origin == pd.Timedelta(minutes=h)).all():
        raise ValueError("Misaligned forecast origins")
    phi = table.filter(regex=r"^lag_[0-9]+$")
    if phi.shape[1] != 60 or not np.isfinite(phi.values).all():
        raise ValueError("Invalid SHAP matrix")
    residual = phi.sum(axis=1)+table.tree_bias
    errors = {}
    for key, a, b, tol in [
        ("persistence", table.persistence, reference.persistence, 1e-8),
        ("replay", table.forecast, reference.xgboost, .005),
        ("residual", residual, table.predicted_change, .02),
        ("reconstruction", residual+table.persistence, reference.xgboost, .02)]:
        np.testing.assert_allclose(a, b, rtol=0, atol=tol, equal_nan=False)
        errors[key] = float(abs(a-b).max())
    return errors


def regimes(train_latest, latest):
    low, high = train_latest.quantile([.25, .75])
    return np.select([latest <= low, latest >= high], ["low", "high"], default="middle"), low, high


def main():
    protocol = verify()
    OUT.mkdir(exist_ok=True)
    y = cesnet()
    summaries, examples, checks = [], [], {}
    common = pd.Timestamp(protocol["test_start"])-pd.Timedelta(minutes=min(HORIZONS))
    for h in HORIZONS:
        rows, frame = test_rows(y, h)
        x = rows.drop(columns="target")
        path = FINAL/f"test_{h}min.csv"
        ref = pd.read_csv(path, index_col=0, parse_dates=["target_time","origin"],
                          usecols=["target_time","origin","persistence","xgboost","actual"])
        np.testing.assert_allclose(frame.actual, ref.actual, rtol=0, atol=1e-8)
        model = xgb.Booster()
        model.load_model(TREES/f"xgboost_{h}min.json")
        model.set_param({"nthread": 3})
        table = explain_rows(model, x, h)
        table["origin"] = frame.origin
        train, _ = partitions(y, h)
        table["regime"], low, high = regimes(train.iloc[:, -2], table.persistence)
        errors = audit(table, ref, h)
        table["actual"] = frame.actual
        dest = OUT/f"shap_{h}min.csv.gz"
        table.to_csv(dest, index_label="target_time", compression={"method":"gzip","mtime":0})
        saved = pd.read_csv(dest, index_col=0, parse_dates=["target_time","origin"])
        audit(saved, ref, h)
        checks[h] = dict(n=len(table), low_max=low, high_min=high, max_error_mbps=errors,
                         reference_sha256=digest(path), output_sha256=digest(dest))
        for label, subset in [("all", table), *table.groupby("regime")]:
            importance = subset[x.columns].abs().mean()
            for name, value in importance.sort_values(ascending=False).items():
                age = int(name[4:])-h
                summaries.append(dict(horizon=h, regime=label, n=len(subset), feature=name,
                                      minutes_before_origin=age, mean_abs_shap_mbps=value,
                                      share_pct=100*value/importance.sum()))
        t = common+pd.Timedelta(minutes=h)
        local = table.loc[t, x.columns].astype(float)
        for name in local.abs().sort_values(ascending=False).index:
            examples.append(dict(horizon=h, origin=common, target_time=t, feature=name,
                                 observed_at=t-pd.Timedelta(minutes=int(name[4:])),
                                 reading_mbps=x.loc[t,name], shap_mbps=local[name]))
        print(h, checks[h], flush=True)
    pd.DataFrame(summaries).to_csv(OUT/"importance.csv", index=False)
    pd.DataFrame(examples).to_csv(OUT/"local.csv", index=False)
    (OUT/"audit.json").write_text(json.dumps(dict(freeze=LOCK_HASH, xgboost=xgb.__version__,
                                                    horizons=checks), indent=2))


if __name__ == "__main__":
    main()
