# AI-Based Network Traffic Prediction

The [frozen CESNET test results](reports/cesnet/final_test.md) are the
primary benchmark. Earlier validation studies document model selection.

Follow the [project status checklist](PROJECT_STATUS.md) for completed
work and remaining research and application milestones.

The [literature review](reports/literature_review.md) positions the project
against prior work and states the research gap and supported contributions.

The [neural horizon study](reports/cesnet/neural_horizons.md) adds five-seed
results at 5 and 60 minutes. Reproduce with `python neural_horizons.py`
then `python report_neural_horizons.py`. The application uses the frozen
XGBoost checkpoints. Existing neural comparison models remain separate.

## Dashboard

The [React dashboard](frontend/README.md) connects to the prediction API
for traffic upload, forecasts, explanations, model comparison and history.
With the API running, start `npm run dev` inside frontend and open
http://127.0.0.1:5173. The initial CESNET chart is historical sample data.

## Prediction API

The [FastAPI service](backend/README.md) exposes saved models, XGBoost
explanations and local SQLite prediction history. Start from this folder
with `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`
and open http://127.0.0.1:8000/docs. Generate or send a real validation
example using `python -m backend.example --send`.

## Revised VMD experiment

The revised transform checks convergence for each RMS-normalized historical
window and exposes any iteration-cap failures. It has a separate output
directory and preserves legacy checkpoints.

    python preflight_revised_vmd.py
    python revised_vmd_experiment.py
    python evaluate_revised_vmd.py
    python report_revised_vmd.py
    python -m unittest

The [revised experiment report](reports/cesnet/revised_vmd.md) documents
settings, results and limitations. Single-window forecasting is available
as `evaluate_revised_vmd.predict(history, kind="gru", seed=41)`, where history
contains 60 consecutive Mbps readings, oldest first.

The [validation report](reports/cesnet/validation.md) extends the baselines
to 5, 15 and 60 minutes and audits the legacy VMD implementation.
Run `python audit_vmd.py`, `python validate_horizons.py`, and
`python report_validation.py` to reproduce. The audit requires vmdpy 0.2.
Earlier VMD results use a fixed 25-sweep transform and need reevaluation
with a convergence rule before final research claims.

## Frozen XGBoost explanations

See the [final TreeSHAP results](reports/cesnet/final_shap.md) for the
5-, 15- and 60-minute test forecasts. With the frozen files in place, run

    python final_shap.py
    python plot_final_shap.py

The application helper below still targets the earlier 15-minute checkpoint.

## Phase 5 · Historical validation explanations

Run after Phase 3 has created its combined validation.csv.
The first command computes native XGBoost TreeSHAP contributions, all
frozen component ablations, and 15 additional Haar-GRU fits.

    python phase5.py
    python report_phase5.py
    python verify_phase5.py
    python -m unittest

See [explainability findings](reports/cesnet/explainability.md) and
[saved outputs](experiments/cesnet/explainability_15min/).
For one new prediction use `explain_prediction.explain(history)` with
60 consecutive observations in Mbps. The dictionary contains the latest
reading, tree bias, predicted change and per-lag SHAP contributions.
Together the latest reading, bias and lag contributions reconstruct the
forecast. Each lag number describes minutes before the target.

## Frozen model CPU efficiency

See the [final profiling report](reports/cesnet/final_efficiency.md).
With the final evaluation files in place, run these commands sequentially
on an otherwise idle machine. They replace the final timing logs and chart.
Update the report text if the measurements change.

    python profile_final.py
    python profile_final_neural.py
    python report_final_efficiency.py
    python -m unittest

The training copies of ridge and XGBoost are discarded. Both benchmark
scripts check the original freeze before timing the saved checkpoints.
The assumed 52.5 W scenario is retained for comparison.

## Phase 4 · Historical validation CPU efficiency

After Phase 3 evaluation run these commands in order. The first command
refits nine models three times and replaces the timing logs. It keeps the
Phase 2 and 3 checkpoints intact.

    python phase4.py
    python efficiency_report.py
    python -m unittest

See the [protocol](reports/cesnet/efficiency.md) and [timing logs](experiments/cesnet/efficiency_15min/).
The Windows benchmark uses project-local .energy and .packages libraries.
The requirements file also supports a separate Python environment.
Power values are fixed scenario inputs from CodeCarbon's fallback on this
computer. Do not interpret them as instrument readings. Review the power
source before using the scenario calculation on different hardware.

## Phase 3 · Windowed decomposition

Run after Phase 2 using the same CESNET archive and Phase 2 validation.csv.
These commands replace the corresponding experiment outputs.

    python -m unittest -v
    python phase3.py
    python evaluate_phase3.py
    python plot_phase3.py

The [Phase 3 directory](experiments/cesnet/decomposition_15min/) stores
checkpoints, forecasts, per-run errors, summary metrics and reconstruction
errors. Evaluation reloads all 20 checkpoints and checks every prediction.
The combined validation file includes the Phase 2 columns. Negative
delta_mae means improvement over the same raw network and seed.

For one forecast, call `evaluate_phase3.predict(history, "haar", "gru", 41)`
from Python with 60 consecutive Mbps values, oldest first. Select haar
or vmd, lstm or gru, and seed 41 through 45. The returned value estimates
the single minute 15 minutes after the final observation.

## Phase 2 · Forecasting models

From the project directory with dependencies installed and CESNET downloaded,
run these commands in order. Reruns replace the corresponding outputs.

    python recurrent.py
    python phase2.py
    python predict.py
    python -m unittest -v

The [results directory](experiments/cesnet/models_15min/) contains model
files, individual predictions, runs.csv (one row per fit), validation.csv
(aligned forecasts) and metrics.csv (mean errors by method). The prediction
check reloads the four new model families and replays the first validation
forecast. Use predict.predict(history) with 60 oldest-to-newest consecutive
Mbps measurements for a new 15-minute forecast.

The local Windows run used Python 3.13.2 and PyTorch CPU with 3 threads.
XGBoost, Statsmodels and Patsy were installed under .packages to leave
the shared Python environment unchanged. A fresh virtual environment
can use the requirements file directly.

See the [research notes and results](reports/cesnet/research.md).
After downloading, run `python explore.py` to rebuild the training profiles
and `python compare.py` for the four-model validation experiment.

The first experiment compares persistence with a daily seasonal naive forecast.
The research question is whether wavelet or VMD preprocessing improves on raw
LSTM forecasts enough to justify its extra computation and energy.

## Run from the project directory

Tested with Python 3.13.2. In a fresh environment run

    python -m pip install -r requirements.txt
    python -m unittest -v
    python baseline.py --demo
    python download.py
    python baseline.py --cesnet

The CESNET run preserves the source timestamp labels without assigning a
timezone. It checks bytes = 60 × byte_rate, then multiplies byte_rate by
8 / 1,000,000 for Mbps. Results are under experiments/cesnet.

The demo generates 14 days of synthetic traffic with a fixed seed. Its files
under experiments/synthetic are for checking the implementation only.

For an independent series use a CSV with columns timestamp (ISO 8601, naive
times treated as UTC) and mbps (nonnegative megabits per second).
Use one observation per minute, timestamped when the observation is available.

    python baseline.py --csv traffic.csv --horizon 15

Outputs under experiments/csv_traffic include metrics.csv and validation.csv.
Repeated runs for the same input stem and horizon replace those outputs.

## Protocol

Predict the single minute ending at time t from data available at t minus
the horizon. Persistence uses the latest known value. Daily uses t minus
24 hours. Horizons range from 1 to 1440 minutes. Observations become
available as the forecast origin advances. Neither method requires fitting.

Split by target time into 70% training, 15% validation and 15% reserved test.
Keep gaps on the minute grid. Exclude validation targets missing either
forecast or the actual value from both scores. Report MAE and RMSE in Mbps
and sMAPE in percent with zero contribution when both values are zero.

## Research sources

- [CESNET-AGG23](https://zenodo.org/records/8053021) is the primary source.
  Run python download.py to fetch or verify the raw archive. Its published
  checksum is checked before writing. Keep the original outside version control.
- [Ferreira et al.](https://doi.org/10.1109/ACCESS.2023.3236261) and the
  [reference implementation](https://github.com/Ferreira-O-Gabriel/Network-Traffic-Prediction)
  guide the planned Milan replication. Evaluate Milan separately in its native units.

Before extending the comparison, fix forecast origins across models, fit
scalers on training data only and compute decompositions within each past
window. Record preprocessing costs alongside model costs. Reserve the test
period until model choices are frozen.
