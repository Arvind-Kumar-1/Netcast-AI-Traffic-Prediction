# CPU efficiency of 15-minute traffic forecasts

This page records the initial validation benchmark. See the
[final CPU profiles](final_efficiency.md) for the frozen models.

The [VMD audit](validation.md) qualifies the 25-sweep implementation
profiled here. Timing and energy scenarios will need recalculation for
any revised VMD iteration or convergence settings.

XGBoost had the lowest validation MAE and ridge had the fastest online
predictions. Haar improved accuracy in both neural architectures at a
training time close to the raw inputs. VMD took 4.67–5.05 seconds for
training preprocessing alone (decomposition step), compared with
0.09–0.11 seconds for Haar. Use XGBoost as the reference for deployment
and retain Haar-GRU for component ablation.

![Accuracy and runtime-based energy scenarios](efficiency.png)

| Model | Train s | Online median ms | Online p95 ms | Batch s | Peak RSS MiB | Wh per 1,000 online calls at 52.5 W |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 1.310 | 0.219 | 0.508 | 0.026 | 810 | 0.00386 |
| Ridge | 0.162 | 0.007 | 0.013 | 0.004 | 829 | 0.00011 |
| ARIMA | 0.028 | 0.068 | 0.188 | 0.010 | 707 | 0.00136 |
| LSTM | 13.719 | 2.163 | 3.062 | 0.343 | 742 | 0.03189 |
| Haar LSTM | 13.891 | 2.043 | 3.093 | 0.456 | 756 | 0.03111 |
| VMD LSTM | 19.444 | 4.028 | 6.167 | 1.479 | 771 | 0.06120 |
| GRU | 22.286 | 1.595 | 2.625 | 0.644 | 747 | 0.02551 |
| Haar GRU | 22.153 | 2.106 | 4.614 | 0.678 | 761 | 0.03611 |
| VMD GRU | 27.158 | 3.096 | 6.438 | 1.570 | 771 | 0.05443 |

All 27 runs matched prior validation predictions within 0.001 Mbps.
See [full metrics](../../experiments/cesnet/efficiency_15min/metrics.csv)
and [run ranges](../../experiments/cesnet/efficiency_15min/ranges.csv).

## Measurement protocol

The benchmark refits nine forecasting models in a shuffled order for
three rounds. Neural seeds are 41, 42 and 43. Classical models repeat
their fixed configurations, including XGBoost's internal seed of 41.
ARIMA uses observations through the first forecast origin. The supervised
models use the same 67,493 historical examples. All runs are checked
against saved predictions on 14,577 validation minutes. The final 15%
remains excluded. No model is selected using the test period.

The Intel Core i5-12450H runs CPU PyTorch 2.8.0 with three Torch threads.
XGBoost also uses three threads. NumPy and Statsmodels use their installed
BLAS defaults. Timing uses the elapsed performance counter. Each training
measurement starts after common data loading and window construction.
It includes model-specific preprocessing, initialization and fitting.
For decomposition models the full training transform is repeated for each
fit. The separate decomposition column is part of preparation time.
The fit column subtracts preparation. Serialization is excluded.

Online timings use 20 warmups and 512 single-window calls spaced across
validation. They include transformation, normalization and prediction from
in-memory arrays. Batch timings cover all validation windows in chunks
of 512. Neither includes network requests or checkpoint loading.
RSS is process resident memory sampled approximately every 10 ms during
training plus start and end readings. It includes imported libraries,
shared datasets and allocator caches from earlier runs. Growth is relative
to each run's starting RSS. Very short peaks can be missed. GPU inference
and GPU memory are outside this CPU experiment.

Parameter counts cover learned neural weights and biases, five AR
coefficients for ARIMA, and 60 coefficients plus an intercept for ridge.
XGBoost has 120 trees. Its parameter cell is blank because tree structure
does not have a directly comparable dense parameter count.

## Energy limits

CodeCarbon 3.0.7 ran offline in process mode. On this host it could not
identify CPU power from a hardware meter or its processor database.
Its fallback assigns 42.5 W to the CPU and 10 W to RAM. The offline
country setting is a placeholder and no carbon estimates are used.
The GPU is excluded because these models execute on CPU. Multiplying
elapsed seconds by 52.5 and dividing by 3,600 gives a constant-power Wh
scenario. It cannot distinguish high and low utilization, attribute power
to this process or establish real energy savings. A metered experiment
would need synchronized energy readings and an idle baseline.

The report uses mean error over three rounds and medians for timing
and memory. The online scenario multiplies each round's mean milliseconds
by 1,000 calls and converts to seconds. Batch Wh covers all 14,577 targets.
Columns are summarized separately, so median components may not sum to the
median total. The earlier five-seed accuracy results remain the primary
forecasting comparison.
