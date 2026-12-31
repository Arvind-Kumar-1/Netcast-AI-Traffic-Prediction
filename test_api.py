import copy
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from backend.main import create_app
from backend.engine import ROOT
from baseline import cesnet


class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.db=Path(cls.temp.name)/"history.sqlite3"
        cls.context=TestClient(create_app(cls.db))
        cls.client=cls.context.__enter__()
        cls.y=cesnet()
        cls.legacy=pd.read_csv(ROOT/"experiments/cesnet/decomposition_15min/validation.csv",nrows=1)
        cls.revised=pd.read_csv(ROOT/"experiments/cesnet/revised_vmd_15min/validation.csv",nrows=1)
        cls.target=pd.Timestamp(cls.legacy.target_time.iloc[0])

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None,None,None)
        cls.temp.cleanup()

    def body(self,h=15,model="xgboost",seed=None):
        origin=self.target-pd.Timedelta(minutes=h)
        series=self.y.loc[:origin].tail(60)
        return dict(model=model,horizon_minutes=h,seed=seed,readings=[
            dict(timestamp=t.tz_localize("UTC").isoformat(),mbps=float(v)) for t,v in series.items()])

    def test_saved_forecasts_all_families_and_seeds(self):
        for model in ["lstm","gru","haar_lstm","haar_gru","vmd_lstm","vmd_gru"]:
            for seed in range(41,46):
                with self.subTest(model=model,seed=seed):
                    response=self.client.post("/v1/predict",json=self.body(model=model,seed=seed))
                    self.assertEqual(response.status_code,201,response.text)
                    row=response.json()
                    source=self.revised if model.startswith("vmd") else self.legacy
                    key=f"revised_vmd_{model.split('_')[-1]}_{seed}" if model.startswith("vmd") else f"{model}_{seed}"
                    self.assertAlmostEqual(row["forecast_mbps"],source[key].iloc[0],delta=.005)
                    self.assertEqual(pd.Timestamp(row["target_time"]),self.target.tz_localize("UTC"))
        for model in ["arima","xgboost_baseline"]:
            row=self.client.post("/v1/predict",json=self.body(model=model)).json()
            key="xgboost" if model=="xgboost_baseline" else model
            self.assertAlmostEqual(row["forecast_mbps"],self.legacy[key].iloc[0],delta=.005)

    def test_tuned_horizons_and_shap(self):
        for horizon in [5,15,60]:
            body=self.body(h=horizon)
            response=self.client.post("/v1/explain",json=body)
            self.assertEqual(response.status_code,201,response.text)
            row=response.json()
            expected=pd.read_csv(ROOT/f"experiments/cesnet/horizons/validation_{horizon}min.csv",nrows=1).xgboost.iloc[0]
            self.assertAlmostEqual(row["forecast_mbps"],expected,delta=.005)
            e=row["explanation"]
            self.assertEqual(len(e["contributions_mbps"]),60)
            total=e["persistence_mbps"]+e["tree_bias_mbps"]+sum(e["contributions_mbps"].values())
            self.assertAlmostEqual(total,row["forecast_mbps"],delta=.03)

    def test_invalid_requests_do_not_write(self):
        body=self.body()
        examples=[]
        for count in [59,61]:
            bad=copy.deepcopy(body)
            bad["readings"]=(bad["readings"]+[bad["readings"][-1]])[:count]
            examples.append(bad)
        for value in [-1,"12",True,1e10,float("nan"),float("inf")]:
            bad=copy.deepcopy(body)
            bad["readings"][0]["mbps"]=value
            examples.append(bad)
        for timestamp in [body["readings"][1]["timestamp"],"2023-01-01T00:00:00","2023-01-01T00:00:01Z"]:
            bad=copy.deepcopy(body)
            bad["readings"][0]["timestamp"]=timestamp
            examples.append(bad)
        for fields in [dict(model="unknown"),dict(horizon_minutes=10),dict(seed=41),
                       dict(model="gru",horizon_minutes=5),dict(model="gru",explain=True),
                       dict(extra=1)]:
            examples.append({**body,**fields})
        count=self.client.get("/v1/predictions").json()["total"]
        for item in examples:
            response=self.client.post("/v1/predict",content=json.dumps(item),headers={"content-type":"application/json"})
            self.assertEqual(response.status_code,422,response.text)
        self.assertEqual(self.client.get("/v1/predictions").json()["total"],count)

    def test_final_benchmarks_and_explanation_replay(self):
        snapshot = self.client.get("/v1/benchmarks").json()
        self.assertEqual(snapshot["period"], "test")
        self.assertEqual(snapshot["targets"], 14578)
        self.assertEqual([g["horizon_minutes"] for g in snapshot["horizons"]], [5,15,60])
        for group in snapshot["horizons"]:
            h = group["horizon_minutes"]
            self.assertEqual(len(group["models"]),10)
            best = group["models"][0]
            self.assertEqual(best["id"],"xgboost")
            self.assertGreater(best["p50_ms"],0)
            self.assertEqual(len(group["shap"]["all"]),60)
            ref = pd.read_csv(ROOT/f"experiments/cesnet/final_shap/shap_{h}min.csv.gz",nrows=1).iloc[0]
            self.target = pd.Timestamp(ref.target_time)
            result = self.client.post("/v1/predict",json={**self.body(h=h),"explain":True}).json()
            self.assertEqual(result["artifact_version"],snapshot["artifact_version"])
            self.assertAlmostEqual(result["forecast_mbps"],ref.forecast,delta=.005)
            terms = result["explanation"]["contributions_mbps"]
            self.assertEqual(len(terms),60)
            for key,value in terms.items():
                self.assertAlmostEqual(value,ref[key],delta=.005)
            self.assertEqual(self.client.get("/v1/predictions/"+result["id"]).json(),result)

    def test_changed_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            exp = Path(directory)/"experiments/cesnet"
            for name in ["final_test/freeze.json","horizons/xgboost_5min.json",
                         "horizons/xgboost_15min.json","horizons/xgboost_60min.json"]:
                (exp/name).parent.mkdir(parents=True,exist_ok=True)
                (exp/name).write_bytes((ROOT/"experiments/cesnet"/name).read_bytes())
            with (exp/"horizons/xgboost_15min.json").open("ab") as f:
                f.write(b" ")
            with TestClient(create_app(Path(directory)/"db.sqlite",directory)) as client:
                self.assertFalse(client.get("/v1/models").json()["models"][0]["available"])
                with self.assertLogs("backend.main",level="ERROR"):
                    self.assertEqual(client.post("/v1/predict",json=self.body()).status_code,503)
                self.assertEqual(client.get("/v1/predictions").json()["total"],0)

    def test_catalog_history_and_persistence(self):
        self.assertEqual(self.client.get("/health").status_code,200)
        catalog=self.client.get("/v1/models").json()["models"]
        self.assertEqual(len(catalog),9)
        self.assertTrue(all(m["available"] for m in catalog))
        result=self.client.post("/v1/predict",json=self.body()).json()
        self.assertEqual(self.client.get("/v1/predictions/"+result["id"]).json(),result)
        with TestClient(create_app(self.db)) as other:
            self.assertEqual(other.get("/v1/predictions/"+result["id"]).json(),result)
        page=self.client.get("/v1/predictions?limit=1").json()
        self.assertEqual(len(page["items"]),1)
        self.assertEqual(self.client.get("/v1/predictions/missing").status_code,404)
        self.assertEqual(self.client.get("/v1/predictions?limit=101").status_code,422)
        self.assertEqual(self.client.get("/v1/predictions?offset=-1").status_code,422)

    def test_concurrent_predictions(self):
        before=self.client.get("/v1/predictions").json()["total"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            responses=list(pool.map(lambda _:self.client.post("/v1/predict",json=self.body()),range(6)))
        self.assertTrue(all(r.status_code==201 for r in responses))
        self.assertEqual(len({r.json()["id"] for r in responses}),6)
        self.assertEqual(self.client.get("/v1/predictions").json()["total"],before+6)

    def test_missing_artifact_is_service_error(self):
        with TestClient(create_app(Path(self.temp.name)/"missing.sqlite3",self.temp.name)) as client:
            with self.assertLogs("backend.main",level="ERROR"):
                response=client.post("/v1/predict",json=self.body())
            self.assertEqual(response.status_code,503)
            self.assertNotIn(self.temp.name,response.text)
            self.assertEqual(client.get("/v1/predictions").json()["total"],0)

    def test_unconverged_vmd_is_rejected(self):
        with patch("backend.engine.decompose",return_value=(None,{"converged":np.array([False])})):
            response=self.client.post("/v1/predict",json=self.body(model="vmd_gru"))
            self.assertEqual(response.status_code,422,response.text)


if __name__=="__main__":
    unittest.main()
