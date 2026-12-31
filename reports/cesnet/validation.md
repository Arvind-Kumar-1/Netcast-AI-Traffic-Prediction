We extended the forecast comparison to three horizons and audited the
custom VMD against a published implementation. These experiments use the
existing training and validation periods. Final test scoring is pending.

The subsequent [revised VMD experiments](revised_vmd.md) address the
convergence issue identified in this audit and report updated scores.

![Horizon results and VMD comparison](validation.png)

The best XGBoost candidate in each horizon's inner training split used
depth 5 and 240 boosting rounds. The candidates were depth 3 with 120
rounds, depth 5 with 120 rounds, and depth 5 with 240 rounds. All use
learning rate 0.08 and seed 41. The final 20% of fitting rows served as
the inner validation period, with fitting labels ending by its first
forecast origin. Each selected model was then fitted on all permitted
training rows. The latest 60 observed minutes remain the only inputs.

| Horizon | Persistence MAE Mbps | Ridge MAE Mbps | Tuned XGBoost MAE Mbps |
|---|---:|---:|---:|
| 5 minutes | 363.36 | 338.28 | 330.56 |
| 15 minutes | 492.45 | 446.88 | 423.19 |
| 60 minutes | 955.42 | 803.54 | 687.28 |

All models scored the same 14,577 validation timestamps at each horizon.
These are horizon-specific models. Saved Phase 2 and 3 checkpoints and
their results remain intact. Additional horizon runs for neural networks
and a second dataset are still pending.

Circular moving-block bootstrap intervals summarize paired absolute
error differences. Each resample contains 14,577 errors, assembled from
blocks of 60, 360 or 1,440 minutes. There are 2,000 draws per comparison
with seed 41. Negative differences favor XGBoost.

| Horizon | XGBoost minus ridge MAE Mbps | 95% interval, 1,440-minute blocks |
|---|---:|---:|
| 5 minutes | -7.72 | [-14.48, -2.00] |
| 15 minutes | -23.69 | [-38.83, -9.09] |
| 60 minutes | -116.27 | [-169.57, -66.95] |

The intervals exclude zero for both ridge and persistence across all
three block sizes. They remain conditional on one roughly ten-day
validation period and one tuning procedure. Bootstrap assumptions,
seasonality, multiple comparisons and validation reuse limit broader
claims. They do not substitute for evaluation on other networks.

The VMD audit uses 128 uniformly spaced complete training windows.
The installed [vmdpy 0.2 reference](https://github.com/vrcarva/vmdpy)
uses the same alpha of 2,000, tau of zero, three modes, fixed DC center
and uniform frequency initialization. Reference inputs are divided by
each window's RMS and outputs scaled back to Mbps. We compare tolerances
of 1e-7 and 1e-10. Mode matching minimizes squared differences across
permutations before calculating error.

| Custom VMD sweeps | Mean mode RMSE vs strict reference Mbps |
|---|---:|
| 25 | 13.042 |
| 100 | 0.321 |
| 500 | 0.164 |

The prior 25-sweep transform is insufficiently converged for some sampled
windows. The mean mode change from 25 to 500 sweeps is 12.975 Mbps. The
strict reference retains some numerical differences from the custom
real-FFT implementation. This audit supports close agreement at a larger
iteration budget on the sampled windows, without establishing identical
algorithms or convergence on every input.

The mean reconstruction RMSE is 232.38 Mbps at 25 sweeps, 230.49 Mbps at
500 sweeps and 230.54 Mbps for the reference at tolerance 1e-7. This
indicates that the reconstruction residual primarily persists under the
chosen tau=0 settings even in the reference implementation. It cannot be
attributed to insufficient iterations alone.

Earlier VMD forecasting, ablation and efficiency results describe the
legacy 25-sweep configuration. They should not be presented as a definitive
comparison of converged VMD with Haar. Before final VMD claims, choose a
convergence rule using training windows, retrain the models and rerun
their dependent evaluations. The audit did not alter saved transforms or
checkpoints.

Reproduce with python audit_vmd.py, python validate_horizons.py and
python report_validation.py. The logs include per-window reference
comparisons, tuning trials, origin-aligned predictions and paired
intervals under experiments/cesnet/vmd_audit and experiments/cesnet/horizons.
