# CPU efficiency of the frozen CESNET models

XGBoost combined the lowest test MAE with a median forecast time below
0.27 ms at every horizon. Ridge offers a useful five-minute alternative
when latency dominates. It took about 1/60 of the time per call and
its MAE was only 0.80 Mbps higher. The paired interval for that error
difference included zero. At 15 and 60 minutes XGBoost reduced MAE
relative to ridge by 17.74 and 118.45 Mbps respectively.

![Median forecast latency and test MAE at three horizons](final_efficiency.png)

## Primary model and linear comparator

| Horizon | Model | Fit s | Fit peak RSS MiB | Median ms | p95 ms | Full batch s | Scenario Wh per 1,000 calls |
|---|---|---:|---:|---:|---:|---:|---:|
| 5 min | XGBoost | 2.245 | 575 | 0.2399 | 0.3852 | 0.0393 | 0.00386 |
| 5 min | Ridge | 0.089 | 546 | 0.0040 | 0.0068 | 0.0020 | 0.00007 |
| 15 min | XGBoost | 2.159 | 574 | 0.2404 | 0.3660 | 0.0360 | 0.00371 |
| 15 min | Ridge | 0.108 | 550 | 0.0040 | 0.0068 | 0.0030 | 0.00009 |
| 60 min | XGBoost | 2.297 | 575 | 0.2641 | 0.4799 | 0.0424 | 0.00437 |
| 60 min | Ridge | 0.133 | 563 | 0.0054 | 0.0076 | 0.0026 | 0.00010 |

## What decomposition costs

At 60 minutes, VMD-GRU improved on raw GRU by 37.85 Mbps in MAE.
Median latency rose from 1.56 to 4.91 ms. Haar-GRU recovered 31.36 Mbps
at 1.88 ms. VMD-GRU still took about 18.6 times as long as XGBoost
and had 54.92 Mbps higher MAE. This comparison uses the five-seed
mean for error and median for latency.

| Preprocessing for 14,578 windows | 5 min (s) | 15 min (s) | 60 min (s) |
|---|---:|---:|---:|
| Raw tensor conversion | 0.0039 | 0.0047 | 0.0041 |
| Haar and conversion | 0.0444 | 0.0300 | 0.0313 |
| Revised VMD and conversion | 6.3040 | 6.2247 | 5.7798 |

VMD preparation accounted for over 92% of median VMD-GRU batch time
at each horizon. At 5 and 15 minutes both decompositions also increased
mean test error relative to the corresponding raw neural model.

Across 18 classical runs and 90 neural checkpoints, all 20,736 timed
single forecasts and all batch outputs matched the saved predictions
within 0.005 Mbps. The largest observed difference was 0.00391 Mbps.

## How the benchmark was run

Both profiling scripts verified the [frozen inputs](../../experiments/cesnet/final_test/freeze.json).
The [test errors](final_test.md) come from the original evaluation.
No hyperparameters, checkpoints or forecast targets changed. The two
lookup baselines (daily and persistence) have no fitted checkpoints
and were excluded from the model timing study.

The benchmark ran on Windows with Python 3.13.2, PyTorch 2.8 CPU and
XGBoost 3.0.4. Torch and XGBoost used three threads each and NumPy used
its installed BLAS defaults. Single forecasts start from 60 ordered
in-memory readings. They include feature transforms, scaling, prediction
and residual reconstruction as applicable. Loading weights, building
windows, API requests, logging and SHAP are excluded.

Each run used 20 warmups followed by evenly spaced test windows.
Ridge and XGBoost each used three repeats of 512 timed calls per horizon.
The six neural families used 128 calls for each of five seeds per
horizon. Columns report medians of run statistics. In particular, p95
is the median of run-level 95th percentiles. Timing can vary with CPU
load, library initialization and scheduling. Very short ridge calls
include appreciable timer and Python overhead.

Batch measurements cover all 14,578 targets at each horizon, in chunks
of 512. Ridge and XGBoost batch times directly measure complete inference.
For each neural method and horizon, the transform was timed once across
the test windows and shared by the ten checkpoints using those inputs.
Each reported neural batch time adds the full transform duration to that
checkpoint's normalization and forward pass. These are component sums,
with shared preprocessing variation absent from the run ranges.
Single calls always recompute their own features.

Training measurements cover the validation-selected XGBoost models and
their closest short-horizon comparator, ridge. Each fit used the original
training rows with preprocessing, excluding data loading, window building
and serialization. The temporary fits were checked against test predictions
and discarded. All reported inference timings use the saved models.
The neural comparison covers inference only.

Process resident memory (RSS) was sampled at the start, roughly every
10 ms and at the end of training and batch operations. Neural batch
peak uses the larger of the transform and forward readings. RSS includes
libraries, data and allocator caches. Short peaks can be missed. Use
checkpoint bytes for disk footprint. RSS does not isolate model size.

Energy columns multiply elapsed seconds by an assumed 52.5 W and divide
by 3,600. The [earlier scenario](efficiency.md) assigns 42.5 W to CPU
and 10 W to RAM. For 1,000 online calls the elapsed seconds equal the
run's mean latency in milliseconds. These figures provide no direct
measurements of electricity use or savings.

## Auditable files

See [summary metrics](../../experiments/cesnet/final_efficiency/metrics.csv),
[run ranges](../../experiments/cesnet/final_efficiency/ranges.csv),
[classical logs](../../experiments/cesnet/final_efficiency/classical.csv),
[neural logs](../../experiments/cesnet/final_efficiency/neural.csv) and
[environment](../../experiments/cesnet/final_efficiency/environment.json).
The [README](../../README.md#frozen-model-cpu-efficiency) gives the run order.
