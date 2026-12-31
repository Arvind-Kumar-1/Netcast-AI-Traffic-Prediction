Netcast is the React dashboard for the prediction API. It runs locally
with Vite, Tailwind, Recharts and Lucide icons.

From the project directory start the API in one terminal

    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

In a second terminal change to frontend, install dependencies and run

    npm ci
    npm run dev

Open http://127.0.0.1:5173. The development proxy forwards /health and /v1
requests to port 8000. No model runs in the browser. The server remains
configured for local use without authentication.

The initial chart shows 60 CESNET validation observations. Generate
forecast sends those readings to the selected saved model and stores
the result through the API. Nothing is predicted automatically on page
load. Model seeds select one saved fit, with 41 as default. The default
forecast uses frozen XGBoost and a 15-minute horizon.

Upload CSV with timestamp and mbps columns or JSON containing a readings
array. A bare JSON array also works. Files must be smaller than 2 MB.
When a file has more than 60 rows, the latest 60 rows in file order
are selected. They must be ordered at one-minute intervals, use explicit
timezone offsets, and contain finite nonnegative Mbps values within
the API's allowed range. The interface converts timestamps to UTC.
The historical sample assigns UTC labels for demonstration because the
source timezone is unconfirmed. No values are streamed from a live network.

The chart displays observations in Gbps for readability. The forecast
is one target minute; the dashed segment connecting it to the last
reading is a visual guide, not a set of intermediate predictions.
All request values and SHAP contributions remain in Mbps.

Include explanation enables native XGBoost TreeSHAP. The display ranks
the six largest contributions by magnitude with their signs. Expand
the list to inspect all 60 or use Export prediction to retain all
60. Contributions explain the predicted change from the latest reading.
Other model families do not expose SHAP through this API.

Compare available models issues one sequential prediction request per
compatible model. Each successful request becomes a history entry.
Errors preserve partial comparison results. Those forecast values
cannot establish accuracy on new inputs without future observations.
The comparison page reads /v1/benchmarks for the three held-out horizons.
Offline it uses a labeled static copy. Switch between accuracy and CPU
profiles, filter TreeSHAP by traffic level, or export a horizon as JSON.
Use XGBoost opens the matching frozen model. Neural benchmark scores
average five seeds. The legacy 15-minute models remain separate.

Prediction history is paginated through SQLite. Inspect opens the
stored response and explanation, with JSON export. Input arrays are
not retained by the API, so history does not reconstruct the original
traffic chart. The dialog supports Escape and keyboard focus containment.

Run these checks inside frontend

    npm test
    npm run build
    npm run test:app

The four input tests cover CSV and JSON parsing, gaps and invalid values,
timezone requirements, window selection and request construction.
The fifth test renders the frozen benchmark snapshot for each horizon.
The separate application test rebuilds the dashboard, starts a temporary
FastAPI instance and Vite preview, and uses Playwright Core with installed
Chrome. Set CHROME_CHANNEL to msedge to use an installed Edge browser.
Set PYTHON to the project interpreter if needed. The test requires the
local model files. It uses a fresh SQLite database and replaces the
[inspection screenshots](../reports/application/README.md).

Regenerate the static sample and measured benchmark snapshot from the
project root with

    python frontend/export_assets.py

This reads existing experiment results and backend/example_request.json.
It does not run experiments or score the reserved test period.

For a production build, serve frontend/dist and forward /v1 and /health
to the API on the same origin. Alternatively, set VITE_API_BASE before
building and configure backend CORS for that specific origin. Public
deployment and authentication are still pending.
