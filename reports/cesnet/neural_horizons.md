This experiment extends the neural forecasting comparison to five and
sixty minutes. It transfers the configurations selected in the
15-minute training-only learning-rate study. All six families retain
learning rate 0.005, 12 hidden units, three epochs, batch size 512 and
seeds 41–45. This is a test of configuration transfer, not a separate
hyperparameter search for each horizon.

| Model | 5-minute MAE Mbps | 15-minute MAE Mbps | 60-minute MAE Mbps |
|---|---:|---:|---:|
| Tuned XGBoost | 330.56 | 423.19 | 687.28 |
| Raw LSTM | 349.00 | 477.20 | 940.42 |
| Haar LSTM | 345.19 | 465.68 | 854.81 |
| Revised VMD LSTM | 353.42 | 472.52 | 840.55 |
| Raw GRU | 343.82 | 471.09 | 781.24 |
| Haar GRU | 342.01 | 462.39 | 744.75 |
| Revised VMD GRU | 354.11 | 468.14 | 743.81 |

Tuned XGBoost has the lowest mean MAE at all three horizons. Haar-GRU
has the lowest neural mean MAE at five and fifteen minutes. At sixty
minutes, revised VMD-GRU and Haar-GRU differ by only 0.94 Mbps.
Their seed standard deviations are 23.20 and 54.73 Mbps respectively,
so that small mean difference does not establish a clear winner.

VMD does not improve five-minute neural MAE over the raw inputs in
this experiment. At sixty minutes both decompositions improve average
neural MAE over the corresponding raw network. These horizon-dependent
results qualify any broad claim that decomposition always helps.

Raw GRU's sixty-minute seed SD is 91.97 Mbps. The short training budget
and transfer of settings from the fifteen-minute task limit conclusions
about the best attainable long-horizon neural performance. The three
horizons also use different fitting cutoffs and target residuals.

![Forecast accuracy across horizons](neural_horizons.png)

For a horizon h, each input contains the 60 observations ending at the
forecast origin. The newest input is h minutes before the target and
the oldest is h+59 minutes before the target. Each target is a single
minute's throughput, rather than an average across the future interval.
The latest input provides the skip connection for residual prediction.

Chronological target boundaries match the existing 70/15/15 protocol.
Fitting labels stop at the first validation forecast origin. This
leaves a horizon-dependent gap between the last fitting target and
the first validation target. All supervised examples with missing
input observations or targets are excluded. Scaling is fitted on
the permitted fitting rows only.

Raw, Haar and revised VMD inputs each feed LSTM and GRU. VMD operates
independently on each historical window and must meet the existing
convergence rule. The extra horizons produce 60 model fits, ten for
each family across the two horizons. Saved checkpoints retain the
horizon, model, input method, seed, rate and VMD configuration.

The 5-, 15- and 60-minute validation targets have identical timestamps.
The histories and fitting cutoff differ by horizon. Neural summaries
average individual run errors over five seeds. They do not average
predictions into an ensemble. XGBoost and ridge comparisons use the
already recorded horizon-specific baselines. XGBoost used its own
training-only tuning at each horizon.

The final test period remains reserved. Findings concern one network
and one validation period. A second dataset, broader tuning and a
configuration freeze are still needed before final research claims.
Current API and dashboard artifacts are retained until new models
are explicitly integrated and profiled.

All 60 new checkpoints were reloaded and reproduced their saved
validation forecasts within 0.005 Mbps. The timestamp checks matched
the 14,577 target minutes in the classical comparison at each horizon.
All 35 Python tests passed, including the generalized input-lag check.

Reproduce with python neural_horizons.py followed by
python report_neural_horizons.py. The experiment directory is
[experiments/cesnet/neural_horizons](../../experiments/cesnet/neural_horizons/).
Rerunning replaces files in that directory. Fifteen-minute comparison
scores are read from the completed neural tuning study.
