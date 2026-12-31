# Netcast | Three-minute demonstration

The automated rehearsal used Chrome at 1366 x 768, the production React build and a local FastAPI server with temporary SQLite history. The times below are speaking cues. A presenter still needs to practice delivery.

| Time | Action and expected evidence |
| --- | --- |
| 0:00–0:30 | Show API connected. Choose the CESNET sample, frozen XGBoost, 15 minutes and explanations. Explain that the last 60 one-minute readings end at 05:33 UTC on 13 April 2023. |
| 0:30–1:00 | Generate forecast. Latest throughput is 6.53 Gbps. The model predicts 7.44 Gbps at 05:48 UTC, about 13.9% higher. This is a prediction from historical inputs. |
| 1:00–1:30 | Expand all 60 contributions. The last reading, tree bias and signed contributions sum to the forecast. These terms explain the model, without establishing causality. |
| 1:30–2:10 | In Model comparison select 60 min. XGBoost and revised VMD-GRU have held-out MAE of 652.40 and 707.31 Mbps. CPU & memory shows median prediction times of 0.2641 and 4.9082 ms on the benchmark machine. These exclude browser latency. Energy figures use assumed power. |
| 2:10–2:35 | Filter global SHAP to low traffic. The reading 59 minutes earlier ranks first at 531.77 Mbps mean absolute contribution. This summarizes many test windows. |
| 2:35–3:00 | Open Prediction history, inspect the new record and download its JSON. Identify release cesnet-frozen-7769a5222d94. |

## Recorded checks

The 15-minute POST returned HTTP 201 and 7438.6341 Mbps. The absolute reconstruction difference was 0.00068 Mbps. The downloaded JSON matched the response. No browser errors were recorded. Separate explanation requests returned 6691.5225 Mbps at five minutes and 9487.1904 Mbps at one hour.

If startup fails, check the terminal and port, then follow [the launch guide](START_HERE.md). For a projector or machine failure use [the slides](presentation/Netcast_defense.pdf) and the [saved dashboard views](reports/application/README.md). Identify these as recorded evidence. For questions about replication, the Milan week-ahead SARIMA scores were reproduced. The neural runs used a shorter training budget.
