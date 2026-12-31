The forecasting API and React dashboard are working locally. The
[final CESNET evaluation](reports/cesnet/final_test.md) is complete.

| Work | Current state |
|---|---|
| CESNET exploration and leakage checks | Completed for the current pipeline |
| Baseline, recurrent and decomposition models | Implemented and evaluated on validation |
| VMD reference audit and convergence revision | Completed, versioned results retained |
| Energy and computational efficiency | Timing and memory measured, energy uses assumptions |
| SHAP and component ablation | Completed for existing checkpoints |
| Prediction API and history storage | Working local prototype |
| React dashboard and upload workflow | Working local prototype |
| Training-only neural tuning | Completed a three-rate, three-epoch search for six families |
| Neural forecasts at additional horizons | Completed 60 additional fits at 5 and 60 minutes |
| Milan dataset and base-paper reproduction | Two-cell validation complete. Published week-ahead SARIMA scores reproduced, neural protocol checked with shorter fits |
| Literature review and contribution assessment | Targeted review complete. Research gap and supported claims documented |
| Configuration freeze and final held-out evaluation | Completed across 3 horizons and 102 runs |
| [Final CPU profiling](reports/cesnet/final_efficiency.md) | Frozen model timings, memory, sizes and constant-power scenarios |
| [Frozen XGBoost explanations](reports/cesnet/final_shap.md) | Completed and verified for 43,734 forecasts |
| Frozen model integration | API and dashboard support all three XGBoost horizons, local and global SHAP, held-out accuracy and CPU benchmarks |
| [Final visual inspection and application tests](reports/application/README.md) | Passed on Chrome at four viewport widths, with 46 Python tests and five frontend tests |
| Public deployment and authentication | Pending |
| Research paper | First draft complete in [Word](paper/traffic_forecasting.docx) and [PDF](paper/traffic_forecasting.pdf). Author details, venue formatting and submission review remain open |
| Major project report | [Editable Word report](project_report/network_traffic_report.docx) and [PDF](project_report/network_traffic_report.pdf) complete. Institutional cover details and any required college formatting remain open |
| Project defense slides | Completed in Spaces with 15 slides, speaker notes and the dashboard walkthrough |
| Viva preparation | [Word guide](viva/Netcast_viva_guide.docx) and [PDF](viva/Netcast_viva_guide.pdf) with 36 questions, a one-minute opening and a timed demo |
| Final demonstration | [Automated Chrome rehearsal](DEMO_REHEARSAL.md) passed with the live API and isolated history. [Submission guide](START_HERE.md) |

The completed [neural tuning study](reports/cesnet/neural_tuning.md) selected
the existing rate of 0.005 for all six families. It used 18 tuning fits
and 30 final validation fits. All 30 checkpoints passed forecast replay
checks and the 34 Python tests passed. This is a limited search within
the existing three-epoch budget.

The [neural horizon study](reports/cesnet/neural_horizons.md) now covers
5, 15 and 60 minutes. The Milan comparison and the
[targeted literature review](reports/literature_review.md) are complete.
The reserved test period has been scored and must stay out of tuning.
The frozen XGBoost models led on MAE at all horizons, with a close
five-minute result against ridge. The application verifies the frozen
XGBoost checkpoints and retains the earlier 15-minute comparison models.

The review positions the benchmark and Milan forecast-boundary audit as
the main research contributions. Direct energy
measurement would strengthen the energy study. If unavailable, retain
the explicit constant-power scenario and its limitations. Mininet/iperf3
validation remains optional.

