# Can an hour of traffic predict demand 15 minutes ahead?

The [revised VMD experiments](revised_vmd.md) now provide a separate,
window-wise convergence-checked comparison. The legacy scores below
remain available for tracing the effect of the revision.

The later [validation audit](validation.md) found that the 25-sweep VMD
configuration below is insufficiently converged on some training windows.
Its reported scores remain results for that configuration. A converged
VMD rerun is required before final comparative claims.

Ridge regression reduced mean absolute error by 9.25% versus carrying
forward the latest reading. This is a validation result on one network
and one horizon. The last 15% is reserved for final evaluation.

## Research foundation

[Ferreira et al. (2023)](https://dspace.networks.imdea.org/handle/20.500.12761/1658?locale-attribute=en)
compare statistical and neural forecasting in terms of fit and computation.
Their Milan experiments concern cellular activity. We adopt the comparative
design and will evaluate Milan separately because its activity units differ
from the throughput measured here. This run is an independent benchmark.

[Boundary problem and data leakage](https://www.researchgate.net/publication/329443818_Boundary_problem_and_data_leakage_A_caveat_for_wavelet-based_forecasting)
raises a methodological risk for wavelet forecasts. Coefficients at the edge
of a historical window can change when future samples are added. Compute DWT
and VMD separately at each origin and test invariance to future changes.

The open question for this project is whether either decomposition reduces
15-minute error relative to a raw LSTM enough to justify preprocessing and
inference energy. Compare identical targets, history, tuning budgets and
hardware across at least five seeds. Report energy per fixed batch and
changes in MAE after removing each component. A broader review of prior
network decomposition studies is needed before claiming novelty.

## Training observations

![Training profiles](traffic.png)

The first 68,028 minute slots in [CESNET-AGG23](https://zenodo.org/records/8053021)
contain 67,727 readings. The two gaps last 288 minutes on February 25 and
13 minutes on March 17. A large spike near the March gap warrants inspection.
Keep observed peaks and exclude incomplete inputs or targets. Filling the
long outage with a constant would manufacture nearly five hours of traffic.

Median weekday throughput peaks at 12.57 Gbps during the 11 o'clock hour.
The weekend peak is 6.29 Gbps during the 19 o'clock hour, using source time.
Weekly correlation (0.893) exceeds daily correlation (0.754), yet copying
last week's level yields larger validation errors. Correlation measures
co-movement and can stay high despite substantial differences in level.

## Reproducible comparison

For a 10:15 target, ridge uses 09:01 through 10:00 inclusive. Standardize
each lag using fitting rows only, center the target and use a fixed L2
penalty of 1. Of 67,507 complete training windows, omit the last 14 labels
because they arrive after the first forecast origin. Freeze the fitted
model and advance observed history each minute. All four methods predict
the same 14,577 targets. No significance test has been performed.

| Method | MAE Mbps | RMSE Mbps | sMAPE % |
|---|---:|---:|---:|
| Ridge | 446.88 | 688.36 | 9.59 |
| Latest observation | 492.45 | 755.49 | 10.42 |
| Previous day | 1534.93 | 2406.69 | 25.52 |
| Previous week | 1585.40 | 2507.24 | 30.29 |

## Phase 2 · Fixed model settings

All models scored the same 14,577 validation minutes. XGBoost, GRU and
LSTM learn the change from the latest observation to the target using
67,493 complete 60-minute histories. Add the predicted change to the
latest observation before scoring. Settings were fixed without a search.

| Model | MAE Mbps | RMSE Mbps | sMAPE % | MAE sample SD across seeds |
|---|---:|---:|---:|---:|
| XGBoost | 431.71 | 661.91 | 9.19 | — |
| GRU | 471.09 | 704.04 | 9.97 | 4.91 |
| ARIMA | 475.63 | 728.81 | 10.03 | — |
| LSTM | 477.20 | 723.97 | 10.11 | 3.63 |

- ARIMA(5,1,0) uses conditional least squares on consecutive differences
  through the first forecast origin, no drift and 15 recursive steps.
  It needs only the last six readings at inference.
- XGBoost uses 120 histogram boosting rounds, maximum depth 5, learning
  rate 0.08, full sampling, squared error and seed 41.
- Each recurrent model uses one layer of 12 hidden units and a linear
  output. Standardize with a single mean and standard deviation from the
  fitting windows. Train for three epochs with Adam, learning rate 0.005,
  MSE and shuffled batches of 512. Average metrics across seeds 41–45.
  The SD describes variation from initialization and training order.

XGBoost reduced MAE by 3.39% relative to ridge. The short training budget
limits conclusions about neural networks. Keep XGBoost as a practical
benchmark and raw LSTM as the control for DWT and VMD. Energy, statistical
significance and generalization to other periods remain unmeasured.
See [all runs](../../experiments/cesnet/models_15min/runs.csv).

## Phase 3 · Decomposition on historical windows

![Validation error by seed](phase3.png)

Each example uses its own 60 observed minutes. No coefficients or center
frequencies are shared across windows. The NumPy Haar implementation
reconstructs three bands from adjacent pairs and groups of four (A2, D2,
D1). The NumPy VMD implementation mirrors 30 samples at each end and uses
three modes ordered by frequency, a fixed DC center, initial centers of
0, 1/6 and 1/3 cycles per minute, alpha 2000, tau 0 and 25 update sweeps.
This fixed iteration budget does not guarantee convergence. No residual
channel was included. The mean absolute difference between the input
and the sum of the three channels across validation windows was 170.36
Mbps for VMD and below 0.001 Mbps for Haar. These are reconstruction
errors, separate from the forecast errors below.

Each channel uses its fitting mean and standard deviation. The target
and residual scale follow Phase 2. Training uses the same 67,493 examples,
optimizer, hidden width, epochs, batch size and seed IDs as Phase 2.
Three channels add 96 LSTM or 72 GRU input weights. This comparison
cannot isolate the effect of decomposition from the extra model capacity.

| Input and model | MAE Mbps | RMSE Mbps | sMAPE % | Seeds improving MAE vs raw |
|---|---:|---:|---:|---:|
| Haar GRU | 462.39 | 691.49 | 9.75 | 5/5 |
| Haar LSTM | 465.68 | 694.38 | 9.82 | 5/5 |
| VMD GRU | 473.35 | 698.95 | 10.12 | 1/5 |
| VMD LSTM | 474.85 | 694.43 | 10.10 | 4/5 |

Haar reduced mean MAE by 2.41% for LSTM and 1.85% for GRU. VMD reduced
RMSE for both networks but increased GRU MAE. XGBoost and ridge still
beat all four configurations on MAE. The 14,577 targets overlap in time,
and five seed runs on one period are not independent replications across
networks or periods. These are exploratory validation results.

For energy profiling include preprocessing, and report cached training
costs separately from end-to-end prediction. A future ablation should
check VMD with a residual channel and a matched-capacity control.
See [per-seed scores](../../experiments/cesnet/decomposition_15min/runs.csv).
