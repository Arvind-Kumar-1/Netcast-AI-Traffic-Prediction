The revised VMD experiments improved average forecasting accuracy over
the legacy 25-update configuration. Haar still had lower MAE for both
networks. These results use the same 14,577 validation minutes and five
seeds. The final test period remains reserved.

![Revised VMD comparison](revised_vmd.png)

| Network | Raw MAE Mbps | Legacy VMD MAE Mbps | Revised VMD MAE Mbps | Haar MAE Mbps |
|---|---:|---:|---:|---:|
| LSTM | 477.20 | 474.85 | 472.52 | 465.68 |
| GRU | 471.09 | 473.35 | 468.14 | 462.39 |

Revised VMD-LSTM had RMSE 693.61 Mbps and sMAPE 10.04%.
Revised VMD-GRU had RMSE 694.55 Mbps and sMAPE 10.05%.
Across the five runs, MAE sample SD was 1.77 Mbps for LSTM and
6.11 Mbps for GRU. The original XGBoost benchmark remains better at
431.71 Mbps MAE, with the separately tuned model reaching 423.19 Mbps.
The neural models retain their original three-epoch budget.

Each 60-minute history is divided by its own RMS, mirrored with 30
samples at each end, and decomposed independently. Three modes use
alpha 2000, tau 0, a fixed DC mode and uniformly initialized centers.
The Nyquist bin is excluded to match the positive-frequency interval
used by the [vmdpy reference](https://github.com/vrcarva/vmdpy).
After each full sweep, the sum of squared complex mode updates divided
by the mirrored length of 120 is compared with 1e-10. Each window stops
independently. A 2,000-iteration cap triggers an explicit failure if the
stopping rule is unmet. Modes are ordered by final frequency and scaled
back to Mbps before training-data channel standardization.

This revision changes convergence, per-window normalization and Nyquist
handling together. Its comparison with the legacy transform does not
isolate the causal effect of convergence alone.

All 67,493 fitting windows converged, averaging 38.25 iterations with
a maximum of 1,620. All 14,577 validation windows also converged,
averaging 40.09 iterations with a maximum of 803. The earlier training
audit's sample of 128 windows all converged with a maximum of 290.
Against vmdpy 0.2 at tolerance 1e-12 on RMS-normalized inputs, the
average matched-mode RMSE was 0.163 Mbps, with a maximum of 1.515 Mbps.
The reference itself has an iteration cap. These checks establish close
numerical agreement on the sample, without guaranteeing equivalence
or convergence for every possible future input.

Training retains 12 hidden units, three input channels, Adam at 0.005,
batch size 512, three epochs and seeds 41–45. Target scaling, the latest
observation skip connection and chronological boundaries follow the
earlier experiments. Validation data are not used to fit scaling or
model parameters. All ten reloaded checkpoints reproduced saved batch
forecasts to within 0.005 Mbps. Separately decomposed first-window
forecasts also passed that tolerance.

Paired comparisons average the absolute errors across seeds separately
at each timestamp. Circular block resampling then compares revised and
legacy VMD on those timestamp errors, using 2,000 draws. With
1,440-minute blocks, revised minus legacy MAE was -2.34 Mbps for LSTM
with a 95% interval of [-4.45, -0.25], and -5.21 Mbps for GRU with an
interval of [-8.88, -1.68]. Intervals using 60- and 360-minute blocks
also excluded zero. These exploratory intervals are conditional on one
validation period, the chosen configurations and the bootstrap
assumptions. They do not establish generalization across networks.

The revised frozen component-removal experiments replace one normalized
channel with zero, its fitting mean. They preserve the latest observation
skip connection and do not refit the model.

| Removed mode | LSTM mean increase in MAE Mbps | GRU mean increase in MAE Mbps |
|---|---:|---:|
| Low frequency | -0.30 | 5.20 |
| Middle frequency | 19.01 | 16.88 |
| High frequency | 6.44 | 4.33 |

Removing the middle or high mode worsened MAE in all five seeds of both
networks. Low-mode removal was less consistent. This is sensitivity
evidence, not a causal attribution or a refitted ablation. The mode sum
still has a reconstruction MAE of 168.13 Mbps and RMSE of 245.85 Mbps
over validation histories. No residual channel is included.

Transforming the training windows once took 16.88 seconds and transforming
validation windows took 3.87 seconds on this run. Models reuse those
features during fitting. For seed 41, three rounds of 128 single-window
forecasts gave median latencies of 3.53 ms for LSTM and 3.27 ms for GRU.
These calls include VMD, normalization and inference, with models already
loaded. The median round's 95th-percentile latencies were 9.31 and
8.52 ms respectively. Timing depends on current system conditions.
The older energy scenarios and memory measurements remain specific to
the legacy transform. No new hardware energy reading was obtained.

The [experiment directory](../../experiments/cesnet/revised_vmd_15min/)
contains configuration metadata, convergence diagnostics for every
window, training records, ten checkpoints and per-seed forecasts,
reference checks, paired intervals, refreshed ablations and timings.
Legacy output directories are preserved. The practical accuracy
comparison continues to favor XGBoost overall and Haar among the
decomposition networks.
