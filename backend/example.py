"""Create a request from the first saved validation origin, or send it locally."""
from datetime import timedelta
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from baseline import cesnet


def payload(horizon=15):
    root = Path(__file__).resolve().parents[1]
    sample = pd.read_csv(root/"experiments/cesnet/horizons/validation_15min.csv",nrows=1)
    origin = pd.Timestamp(sample.origin.iloc[0])
    # Source timezone is unconfirmed. Assign UTC labels for the example only.
    data = cesnet().loc[:origin].tail(60)
    return dict(model="xgboost",horizon_minutes=horizon,explain=True,
        readings=[dict(timestamp=t.tz_localize("UTC").isoformat(),mbps=float(v)) for t,v in data.items()])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--send",action="store_true")
    args=parser.parse_args()
    body=payload()
    out=Path(__file__).resolve().parent/"example_request.json"
    out.write_text(json.dumps(body,indent=2))
    print("Wrote",out)
    if args.send:
        import httpx
        response=httpx.post("http://127.0.0.1:8000/v1/predict",json=body,timeout=60)
        response.raise_for_status()
        print(json.dumps(response.json(),indent=2))
