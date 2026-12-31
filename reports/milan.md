# Milan validation comparison

The [week-ahead replication](milan_week.md) evaluates the published
cell 1051 experiment separately from this two-cell validation study.

We used the [reference authors’ preprocessed Milan activity series](https://github.com/Ferreira-O-Gabriel/Network-Traffic-Prediction).
Cells 951 and 952 have identical files, so we scored cells 950 and 951.
Each series has 1,488 hourly observations. The files contain activity
values in their original units. The output indices are offsets from the
start of each file.

The first 50 days supply fitting data and the following five days supply
120 validation targets per cell and horizon. Fitting labels stop at the
first validation forecast origin. Days 56–62 are reserved. Forecasts
predict one hourly value at either one or six hours ahead from 60 hourly
readings. Daily and weekly baselines copy the corresponding hour from
the preceding day or week.

We fitted all model weights separately on each Milan cell. XGBoost used
depth 5 and 240 rounds. Raw, Haar and revised VMD LSTM and GRU used the
CESNET configurations, including the three-epoch budget and five seeds.
The 60-sample lookback spans 60 hours here. This experiment measures
transfer of the model settings to a different dataset and sampling
interval. The authors’ published week-ahead procedure differs from these
rolling short-horizon forecasts and remains a separate replication task.

| Cell | Horizon | Best MAE model | MAE | XGBoost MAE | Best neural MAE |
|---|---|---|---|---|---|
| 950 | 1 hour | Ridge | 3.351 | 3.420 | 3.699 (VMD-GRU) |
| 950 | 6 hours | Ridge | 3.982 | 3.985 | 9.624 (Haar-GRU) |
| 951 | 1 hour | XGBoost | 2.455 | 2.455 | 2.834 (Haar-GRU) |
| 951 | 6 hours | Weekly naive | 3.258 | 3.349 | 6.448 (Haar-GRU) |

Ridge and weekly naive have nearly identical MAE on the six-hour task
for cell 951. The rankings are descriptive and cover two distinct cells
from one city. The five-day validation period limits conclusions about
seasonal performance. MAE and RMSE are in source activity units.

Run `python milan.py` from the project root to reproduce the comparison.
It downloads missing CSVs and verifies the recorded SHA-256 hashes.
The [experiment outputs](../experiments/milan/) contain 120 neural fits,
20 baseline runs, per-target forecasts, and aggregate scores.
