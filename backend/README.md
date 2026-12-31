The prediction API serves the saved research models and records successful
forecasts in SQLite. It does not train models during requests.

From the project directory start it with

    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000/docs for interactive documentation or
http://127.0.0.1:8000/redoc for the reference view.

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Check service liveness and count available artifact sets |
| GET | /v1/models | List model versions, horizons and seed choices |
| GET | /v1/benchmarks | Frozen CESNET test accuracy, CPU profiles and global TreeSHAP by horizon and traffic level |
| POST | /v1/predict | Forecast and optionally explain |
| POST | /v1/explain | Forecast with XGBoost SHAP explanation |
| GET | /v1/predictions | Read saved forecasts with limit and offset |
| GET | /v1/predictions/{id} | Retrieve a saved forecast |

Each request contains readings, model, horizon_minutes, optional seed and
optional explain. Supply exactly 60 readings in oldest-first order.
Every reading has a timezone-aware timestamp at a whole minute and a
finite numeric mbps value between zero and one billion. This broad input
bound protects numerical calculations; it does not describe the model's
training range. Consecutive timestamps must be exactly one minute apart
after converting to UTC. All values use decimal megabits per second.
Timestamps represent when readings became available.

Generate a complete working JSON example with

    python -m backend.example

It writes backend/example_request.json from the first validation origin.
The original dataset's timezone is unconfirmed, so the example assigns
UTC labels for demonstration. Its numeric values still match the saved
forecast. Use your observations' actual offsets for live inputs.
Send the example to the running service with

    python -m backend.example --send

To check the live endpoints and compare two forecasts with saved results,
run python -m backend.smoke after generating the example. This writes two
demonstration predictions to local history.

Or send the saved JSON from PowerShell

    Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/predict -ContentType application/json -InFile backend/example_request.json

The default model is frozen XGBoost at 15 minutes. It supports 5-, 15- and
60-minute horizons. xgboost_baseline serves the earlier 120-round model.
The API checks the freeze and checkpoint hashes before loading each
240-round booster and retains the verified model in memory. Restart
after a release change. Stored results keep their original artifact version.
The benchmark response includes the freeze hash, source dates and target
count. Its SHAP feature names count back from the target. Age counts back
from the latest observation. A missing or inconsistent release returns 503
on the affected endpoint.

ARIMA and all neural networks support 15 minutes. Available neural names
are lstm, gru, haar_lstm, haar_gru, vmd_lstm and vmd_gru. VMD names select
the revised convergence-controlled checkpoints. Neural requests may
select seeds 41–45, with 41 as default. A response comes from one model
fit, rather than an ensemble. Seed selection is rejected for XGBoost
and ARIMA. Checkpoint versions are included in every response.

The response contains a unique id, creation time, origin, target_time,
latest_mbps, forecast_mbps, model version, selected seed and inference_ms.
The target is one minute's throughput at origin plus the requested
horizon; it is not an average across that horizon. Raw forecasts are
preserved, including negative values if a model produces one. There is
no calibrated prediction interval. Inference time includes cold loading
on a model's first request and excludes SQLite persistence and HTTP
transport. Cached models are reused. A lock serializes inference within
each worker. The default launch uses one worker and three Torch threads.

XGBoost explanations include the latest observed value, tree bias and
signed contributions from 60 lags. Lag numbers count minutes before the
target. Add persistence_mbps, tree_bias_mbps and contributions_mbps to
reconstruct forecast_mbps within floating-point tolerance. Contributions
explain the predicted change under the model's tree attribution
convention. Correlated lags limit causal interpretation.

Successful POST requests return 201 and persist response metadata and
explanations to backend/data/predictions.sqlite3. Raw reading arrays are
not stored. Database access uses separate, explicitly closed connections
and parameterized queries. Set TRAFFIC_DATABASE to choose another file.
History pages default to 20 records, with a maximum of 100. There is no
automatic history retention limit.

Invalid inputs or VMD nonconvergence return 422, missing predictions
return 404, and unavailable model artifacts or database operations
return 503. Input validation errors omit submitted traffic values.
Health indicates liveness; the catalog's available flag checks file
presence. Actual artifact loading is checked when a model is requested.

This service is configured for local development without authentication.
Keep the 127.0.0.1 binding for this setup. The frontend origins
http://localhost:5173 and http://127.0.0.1:5173 are permitted by CORS.
Authentication and deployment configuration remain future work.

Run python -m unittest test_api -v for API checks. The tests replay saved
forecasts for every supported family, horizon and seed, verify SHAP
additivity and timestamp handling, and exercise invalid input, concurrent
requests, SQLite persistence, missing artifacts and VMD nonconvergence.
