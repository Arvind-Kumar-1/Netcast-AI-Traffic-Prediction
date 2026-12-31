# What drives the frozen XGBoost forecasts?

The latest reading had the largest mean absolute contribution to the
predicted change at every horizon. At 60 minutes the oldest observation
in the one-hour history ranked second overall and first during low traffic.

![Global and local TreeSHAP explanations for the three horizons](final_shap.png)

## Which parts of the history matter?

Each model sees 60 readings. Age zero means the latest available minute.
Age 59 means the earliest. The stored feature name counts back from the
target, so age 59 corresponds to `lag_64`, `lag_74` and `lag_119`
for the three horizons respectively.

| Horizon | Highest mean absolute SHAP (Mbps) | Second highest (Mbps) | Share from ages 0–4 |
|---|---:|---:|---:|
| 5 min | Age 0 · 566.6 | Age 5 · 160.2 | 45.3% |
| 15 min | Age 0 · 626.5 | Age 5 · 148.0 | 43.2% |
| 60 min | Age 0 · 542.1 | Age 59 · 414.7 | 33.3% |

The share divides the sum of the five most recent mean absolute
contributions by the sum across all 60 features. Signed contributions
can offset one another. These shares describe attribution magnitude and
cannot be interpreted as percentages of forecast accuracy or traffic.

### Traffic level at forecast time

The lower and upper quartiles of the latest reading in each model's
training rows define the low and high groups. Middle covers the rest.
The group assignment uses only information available at the origin.

| 60-minute group | Targets | Age 0 mean absolute SHAP (Mbps) | Age 59 (Mbps) |
|---|---:|---:|---:|
| Low | 3,471 | 163.6 | 531.8 |
| Middle | 8,424 | 346.2 | 342.5 |
| High | 2,683 | 1,646.9 | 489.9 |

For the 5- and 15-minute models, age zero ranked first in every group.
Nearby readings are correlated, so several lags can share predictive
information. These rankings describe model behavior on this test period.
They cannot establish causality or predict the effect of removing a lag.

## Three forecasts from one history

The earliest shared test origin was 23 April 2023 at 08:40 in dataset
time. All models saw the same readings ending at **3,624.43 Mbps**.
XGBoost predicts a change from that reading. Add the tree bias and the
60 signed contributions to the latest reading to recover the forecast.
All values below are in Mbps and rounded independently.

| Target | Tree bias | Sum of contributions | Predicted change | Forecast | Actual |
|---|---:|---:|---:|---:|---:|
| 08:45 | +1.38 | +77.87 | +79.25 | 3,703.68 | 3,445.32 |
| 08:55 | +4.10 | +129.21 | +133.31 | 3,757.73 | 3,980.01 |
| 09:40 | +2.50 | +208.70 | +211.20 | 3,835.63 | 3,595.38 |

For 08:45 the latest reading contributed +327.00 to the tree adjustment.
The readings eight and five minutes earlier contributed −105.46 and
−71.17. For 09:40 the largest adjustment came from the oldest reading,
at 07:41, which contributed +315.36. The actual outcome appears only
for comparison. SHAP explains how a forecast was formed even when its
direction turned out to be wrong.

## Reproduction and integrity

Run `python final_shap.py` then `python plot_final_shap.py` from the
project root. The analysis checks the freeze, model feature order,
origins and stored forecasts. XGBoost's native exact TreeSHAP ran with
`pred_contribs=True` and `approx_contribs=False` on 14,578 targets per
horizon. The saved files were read back and checked. Maximum absolute
reconstruction differences were 0.00162, 0.00453 and 0.00514 Mbps
respectively, within the 0.02 Mbps absolute tolerance. Direct model
replay differed by less than 0.000001 Mbps. No model was refitted.

Download the [global and traffic-level rankings](../../experiments/cesnet/final_shap/importance.csv),
[shared-origin example](../../experiments/cesnet/final_shap/local.csv)
and [audit with thresholds and hashes](../../experiments/cesnet/final_shap/audit.json).
Full signed contributions are stored as compressed CSVs for
[5 minutes](../../experiments/cesnet/final_shap/shap_5min.csv.gz),
[15 minutes](../../experiments/cesnet/final_shap/shap_15min.csv.gz)
and [60 minutes](../../experiments/cesnet/final_shap/shap_60min.csv.gz).
