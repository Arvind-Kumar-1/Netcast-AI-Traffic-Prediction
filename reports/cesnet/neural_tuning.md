The learning-rate search selected the existing rate of 0.005 for all six
neural model families. This limited search therefore supports keeping
their current configurations. It does not establish that the networks
are fully optimized.

![Neural tuning comparison](neural_tuning.png)

Each family tested Adam learning rates 0.001, 0.003 and 0.005 with seed
41. Model width stayed at 12 hidden units, training lasted three epochs,
and batch size stayed at 512. Raw, Haar and revised VMD each used LSTM
and GRU. All inputs were the same 60-minute histories for a target
15 minutes ahead.

Selection used the last 20% of fitting rows as an inner validation
period. Inner fitting labels ended by the first inner forecast origin,
15 minutes before its target. Means, standard deviations and target
scales were fitted on inner fitting rows only. Haar and VMD transforms
used only their individual past windows. No outer validation labels
participated in selecting learning rates.

After selection, each family was fitted on all permitted outer training
rows for seeds 41–45 and evaluated on the existing 14,577 validation
targets. This produced 18 tuning fits and 30 final validation fits.
Checkpoint files include the selected rate and transformation settings.
The final test period remains reserved.

| Family | Selected learning rate | Inner validation MAE Mbps |
|---|---:|---:|
| Raw LSTM | 0.005 | 424.15 |
| Raw GRU | 0.005 | 410.12 |
| Haar LSTM | 0.005 | 412.77 |
| Haar GRU | 0.005 | 409.61 |
| Revised VMD LSTM | 0.005 | 415.76 |
| Revised VMD GRU | 0.005 | 414.82 |

Inner and outer validation periods have different traffic distributions.
Their absolute errors should not be treated as scores on the same data.
The per-trial records retain unsuccessful learning-rate candidates.

The inner split contains 53,980 fitting rows and 13,499 selection targets.
The selected configurations were then fitted on 67,493 outer fitting
rows. Reloading all 30 saved checkpoints reproduced the recorded
validation forecasts within 0.005 Mbps. All 34 Python tests passed.

| Family | Outer validation MAE Mbps | Outer validation RMSE Mbps |
|---|---:|---:|
| Haar GRU | 462.39 | 691.49 |
| Haar LSTM | 465.68 | 694.38 |
| Revised VMD GRU | 468.14 | 694.55 |
| Raw GRU | 471.09 | 704.04 |
| Revised VMD LSTM | 472.52 | 693.61 |
| Raw LSTM | 477.20 | 723.97 |

These scores agree with the earlier configurations at reporting
precision. The search did not produce an accuracy improvement. The
application continues using its existing checkpoints.

This search covers learning rate only, under the existing short training
budget and one chronological inner split. Initialization for selection
uses a single seed. Hidden width, regularization, history length, epoch
budget and other architecture choices were not optimized. XGBoost used
three candidate configurations in its separate training-only search,
but equal candidate counts do not imply equal computational budgets.

The [experiment directory](../../experiments/cesnet/tuned_neural_15min/) retains
the protocol, all tuning trials, selected rates, checkpoints, forecasts,
replay checks, comparisons and paired intervals. The application continues
to serve its existing versioned checkpoints. Its benchmark snapshot is
not automatically replaced by intermediate research outputs.

Reproduce from the project directory with python tune_neural.py followed
by python report_neural_tuning.py. Reruns replace the files in this
versioned experiment directory. All other experiment directories remain
separate.
