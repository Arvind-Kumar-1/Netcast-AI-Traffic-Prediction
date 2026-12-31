# Netcast | Examiner guide

Open [the report](project_report/network_traffic_report.pdf) for the study or [the slides](presentation/Netcast_defense.pdf) for the defense. The [paper](paper/traffic_forecasting.pdf), [viva guide](viva/Netcast_viva_guide.pdf) and [rehearsal](DEMO_REHEARSAL.md) accompany the software. The documents archive can be read separately. Use the full archive for all links and commands.

## Run the dashboard

Extract the entire project to a writable folder. Open PowerShell inside Netcast, alongside run_demo.py. Use 64-bit Python 3.13 (tested with 3.13.2). Allow internet access and disk space for the initial package installation, including PyTorch.

```powershell
python verify_package.py
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe run_demo.py
```

Open http://127.0.0.1:8000 in Chrome. The API reference is at /docs. If the port is busy, append --port 8010 and use that port in the address. On subsequent launches run just the last command. Stop with Ctrl+C. The built UI, weights and sample are included. Once dependencies are installed, the local demonstration works offline. History is saved under backend/data by default. Use sample data on a trusted machine. The server binds to loopback and has no login.

## Review and reproduce

- [Study results](reports/cesnet/final_test.md), [runtime measurements](reports/cesnet/final_efficiency.md), [SHAP](reports/cesnet/final_shap.md) and [literature review](reports/literature_review.md) document the claims. The sample is a historical replay. The held-out metrics come from a separate evaluation.
- See [research instructions](README.md) for the experiments. In a separate working copy install requirements.txt in the virtual environment. Use its Python for download.py and then verify_cesnet.py to check the saved forecasts against [CESNET-AGG23](https://zenodo.org/records/8053021). Milan data sources and hashes are recorded in milan.py and [the week-ahead study](reports/milan_week.md). Raw datasets, installed libraries and personal prediction history are excluded.
- To repeat the browser test, install Node 22 and Chrome, run npm.cmd ci inside frontend, then run node frontend/rehearse.mjs . from the project root with the Python environment active. The browser test creates a temporary database. Node is optional for ordinary use.
- The editable report, paper and viva guide are beside their PDFs. The offline slides are a fixed rendering. Before institutional filing, supply approved author, student, supervisor and college details and check the required template and declarations. The paper is a research draft.
