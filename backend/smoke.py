"""Exercise the running local server using the generated validation example."""
from pathlib import Path
import json
import httpx
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def main():
    body=json.loads((ROOT/"backend/example_request.json").read_text())
    with httpx.Client(base_url="http://127.0.0.1:8000",timeout=60,trust_env=False) as client:
        for path in ["/health","/v1/models","/docs","/openapi.json"]:
            response=client.get(path)
            response.raise_for_status()
        response=client.post("/v1/predict",json=body)
        response.raise_for_status()
        prediction=response.json()
        expected=pd.read_csv(ROOT/"experiments/cesnet/horizons/validation_15min.csv",nrows=1).xgboost.iloc[0]
        assert abs(prediction["forecast_mbps"]-expected)<.005
        recovered=client.get("/v1/predictions/"+prediction["id"])
        recovered.raise_for_status()
        assert recovered.json()==prediction
        invalid={**body,"readings":body["readings"][:-1]}
        assert client.post("/v1/predict",json=invalid).status_code==422
        assert client.get("/v1/predictions/missing").status_code==404
        neural={**body,"model":"vmd_gru","explain":False,"seed":41}
        response=client.post("/v1/predict",json=neural)
        response.raise_for_status()
        revised=response.json()
        expected=pd.read_csv(ROOT/"experiments/cesnet/revised_vmd_15min/validation.csv",nrows=1).revised_vmd_gru_41.iloc[0]
        assert abs(revised["forecast_mbps"]-expected)<.005
        print(json.dumps(dict(status="passed",xgboost_mbps=prediction["forecast_mbps"],
            revised_vmd_gru_mbps=revised["forecast_mbps"],
            shap_reconstruction_error_mbps=prediction["explanation"]["reconstruction_error_mbps"],
            prediction_id=prediction["id"]),indent=2))


if __name__=="__main__":
    main()
