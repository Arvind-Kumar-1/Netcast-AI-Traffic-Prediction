# CESNET-AGG23 held-out evaluation

The [computational efficiency report](final_efficiency.md) pairs these
errors with CPU time and memory for the frozen models.
The [TreeSHAP report](final_shap.md) explains the XGBoost forecasts
at all three horizons.

XGBoost had the lowest mean absolute error (MAE) at all three horizons.
Its advantage over ridge was clear at 15 and 60 minutes. At five minutes
the paired interval included zero and ridge had slightly lower RMSE
(424.79 versus 424.84 Mbps).

## Primary model

| Horizon | MAE (Mbps) | RMSE (Mbps) | sMAPE | MAE reduction vs persistence | MAE difference vs ridge, Mbps (95% interval) |
|---|---:|---:|---:|---:|---:|
| 5 min | 300.27 | 424.84 | 6.60% | 9.77% | −0.80 [−5.53, 4.31] |
| 15 min | 384.08 | 530.16 | 8.50% | 14.25% | −17.74 [−32.17, −3.82] |
| 60 min | 652.40 | 876.33 | 14.41% | 28.84% | −118.45 [−182.44, −57.83] |

## Test MAE in Mbps

Neural entries show the mean and sample standard deviation of five
individual seed scores. We did not ensemble the predictions.

| Model | 5 min | 15 min | 60 min |
|---|---:|---:|---:|
| Daily | 1472.23 | 1472.23 | 1472.23 |
| Persistence | 332.80 | 447.93 | 916.85 |
| Ridge | 301.07 | 401.83 | 770.84 |
| XGBoost | **300.27** | **384.08** | **652.40** |
| Raw LSTM | 316.32 ± 3.64 | 432.03 ± 3.72 | 908.71 ± 8.48 |
| Haar LSTM | 319.30 ± 4.36 | 436.30 ± 4.21 | 837.09 ± 72.39 |
| Revised VMD LSTM | 323.86 ± 1.67 | 440.35 ± 3.01 | 824.23 ± 56.12 |
| Raw GRU | 311.35 ± 4.33 | 428.96 ± 4.16 | 745.16 ± 93.07 |
| Haar GRU | 316.63 ± 1.92 | 433.06 ± 0.92 | 713.81 ± 47.87 |
| Revised VMD GRU | 324.82 ± 1.33 | 432.64 ± 8.09 | 707.31 ± 22.22 |

The [validation study](neural_horizons.md) favored Haar-GRU among neural
models at 5 and 15 minutes. Raw GRU led those neural comparisons on test.
Both decompositions increased mean MAE at both shorter horizons for
each architecture. At 60 minutes, revised VMD reduced MAE by 84.48 Mbps
for LSTM and 37.85 Mbps for GRU relative to raw inputs. Haar reduced
it by 71.62 and 31.36 Mbps, respectively. The best neural mean,
VMD-GRU, still trailed XGBoost by 54.92 Mbps at 60 minutes.
Seed variability and the short training budget limit conclusions about
the ranking of neural methods.

## Evaluation design and audit

The [freeze](../../experiments/cesnet/final_test/freeze.json) selected
XGBoost by validation MAE before test inference. It records SHA-256
checksums for the data, code, 90 neural checkpoints, three tree
ensembles and three ridge fits. XGBoost used depth 5, 240 rounds and
learning rate 0.08. Neural fits used seeds 41–45, 12 hidden units,
three epochs, batch size 512 and rate 0.005. Ridge coefficients were
reconstructed from the original training rows with penalty 1.
No validation or test labels were added to fitting.

The chronological 70/15/15 split gave 14,578 test minutes from
2023-04-23 08:45 through 2023-05-03 11:42 inclusive in dataset time.
All models scored every minute. At target t and horizon h the learned
models use t−h−59 through t−h inclusive. Earlier test observations become
available as the origin advances. Each forecast predicts one minute of
throughput. Persistence uses t−h and daily uses t−1440. Decomposition
uses only the history at that origin. All revised VMD windows converged.

Intervals use paired absolute error differences, averaged across neural
seeds at each timestamp before resampling. We used 2,000 circular block
bootstrap draws, seed 41 and 360-minute blocks. The ridge comparison
retains the same interpretation with 60- and 1,440-minute blocks.
Intervals describe temporal variation conditional on the fitted models.
They do not adjust for multiple comparisons or capture retraining
uncertainty. The single test period covers about ten days on one network.
Future tuning needs a new untouched period for independent evaluation.

## Reproduction

From the project root, run `python verify_cesnet.py` to check the saved
timestamps, baseline inputs and all run metrics. Run
`python evaluate_cesnet.py` to regenerate the CSVs from the verified
freeze. Preserve the original manifest and model files.
`freeze_cesnet.py` documents the initial lock and refuses to replace it.

See [all metrics](../../experiments/cesnet/final_test/metrics.csv),
[individual runs](../../experiments/cesnet/final_test/runs.csv) and
[paired intervals](../../experiments/cesnet/final_test/intervals.csv).
The same directory contains the timestamped predictions at each horizon.
