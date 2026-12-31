# Final application inspection

The local Netcast build passed the browser workflow in headless Chrome
159 on Windows. The production React bundle connected to FastAPI on
temporary loopback ports. The test created 13 sample predictions in a
disposable SQLite database. Existing history and frozen models were
left unchanged.

## Results

| Check | Evidence |
|---|---|
| Python suite | 46 passed, including frozen checkpoint integrity, forecast replay and SHAP reconstruction |
| Frontend suite | Five passed, covering input validation, request construction and rendered benchmarks |
| Production build | Vite build succeeded |
| Forecasting | The same sample produced 6,691.52, 7,438.63 and 9,487.19 Mbps at 5, 15 and 60 minutes. All three responses carried the frozen version and reconstructed within 0.02 Mbps using 60 contributions |
| Uploads and exports | CSV and JSON accepted, empty CSV rejected, exported prediction matched the API response, benchmark export matched the selected horizon |
| Comparisons | All nine compatible models returned results at 15 minutes. Each held-out benchmark view showed ten models. CPU metrics, low-traffic SHAP rankings and expansion to 60 readings worked |
| History | Pagination, saved SHAP detail, Escape dismissal and the mobile Inspect button passed |
| Recovery | A simulated health failure displayed the saved benchmark snapshot. Reconnecting restored recorded API results and the XGBoost action |

The normal workflow produced no browser console errors or uncaught page
errors. The offline test deliberately returned HTTP 503 for the health
check after that assertion. Request timings visible in screenshots may
include model loading and SHAP. Use the [CPU profiles](../cesnet/final_efficiency.md)
for comparable warm inference times.

## Visual inspection

| Chrome viewport | Captures |
|---|---|
| 1440 × 960 | [Forecast and local SHAP](forecast.png) · [Accuracy](accuracy.png) · [CPU and memory](efficiency.png) |
| 1024 × 768 | [Forecast without SHAP](tablet.png) · [History](history.png) |
| 390 × 844 | [Forecast](mobile-forecast.png) · [History](mobile-history.png) · [Saved explanation](history-detail.png) · [Benchmarks](mobile-benchmark.png) |
| 360 × 800 | [CPU table scrolled to the right](mobile-cost.png) |

History now uses compact cards on phones. The benchmark table scrolls
inside its panel and keeps the model column in view. Secondary text and
SHAP bars have stronger contrast. The dashboard includes a local favicon.
The final captures showed no page-level horizontal overflow. Phone and
tablet checks used resized browser viewports. Physical devices, other
browser engines, high load and public hosting were outside this review.

## Repeat the checks

Run `python -m unittest` at the project root. In the frontend directory
run `npm ci`, `npm test` and `npm run test:app`. See the
[browser test](../../frontend/application.test.mjs) and
[environment instructions](../../frontend/README.md).
