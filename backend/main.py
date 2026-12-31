from contextlib import asynccontextmanager
from datetime import datetime,timedelta,timezone
import logging
import os
from pathlib import Path
import sqlite3
from time import perf_counter
from uuid import uuid4
import torch
from fastapi import FastAPI,HTTPException,Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from backend.engine import Engine,ROOT,ArtifactUnavailable,InferenceFailure
from backend.schemas import ForecastRequest,ForecastResponse,PredictionHistory
from backend.storage import Store
from backend.release import benchmarks

logger = logging.getLogger(__name__)


def create_app(database_path=None,model_root=ROOT):
    @asynccontextmanager
    async def lifespan(app):
        torch.set_num_threads(3)
        app.state.engine = Engine(model_root)
        app.state.store = Store(database_path or os.environ.get(
            "TRAFFIC_DATABASE",str(ROOT/"backend/data/predictions.sqlite3")))
        yield

    app = FastAPI(title="Network Traffic Prediction API",version="0.2.0",
        description="Local research prototype. Input and output throughput are in Mbps.",
        lifespan=lifespan)
    app.add_middleware(CORSMiddleware,
        allow_origins=["http://localhost:5173","http://127.0.0.1:5173"],
        allow_methods=["GET","POST"],allow_headers=["Content-Type"])

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request,exc):
        # Do not echo invalid NaN values or submitted traffic into the response.
        errors = [dict(loc=list(e["loc"]),msg=e["msg"],type=e["type"]) for e in exc.errors()]
        return JSONResponse(status_code=422,content={"detail":errors})

    @app.get("/health")
    def health():
        catalog = app.state.engine.models()
        return dict(status="ok",service="traffic-prediction",version="0.2.0",
                    model_artifact_sets_available=sum(m["available"] for m in catalog))

    @app.get("/v1/models")
    def models():
        return dict(models=app.state.engine.models())

    @app.get("/v1/benchmarks")
    def recorded_benchmarks():
        try:
            return benchmarks(app.state.engine.root)
        except (OSError, ValueError, KeyError, TypeError):
            logger.exception("Benchmark data unavailable")
            raise HTTPException(503,"Frozen benchmark data unavailable")

    def execute(body,force_explain=False):
        if force_explain and not body.model.startswith("xgboost"):
            raise HTTPException(422,"Explanations are available for XGBoost models")
        start = perf_counter()
        try:
            forecast,explanation,version = app.state.engine.forecast(
                body.model,[r.mbps for r in body.readings],
                body.horizon_minutes,body.seed,body.explain or force_explain)
        except ArtifactUnavailable:
            logger.exception("Could not load requested artifact")
            raise HTTPException(503,"Requested model artifact is unavailable")
        except InferenceFailure as exc:
            raise HTTPException(422,str(exc))
        duration = (perf_counter()-start)*1000
        origin = body.readings[-1].timestamp.astimezone(timezone.utc)
        neural = body.model not in ["xgboost","xgboost_baseline","arima"]
        warnings = ["Research prototype. Accuracy on your network has not been established."]
        if forecast < 0:
            warnings.append("Model returned a negative forecast; the raw result is preserved.")
        result = ForecastResponse(id=str(uuid4()),created_at=datetime.now(timezone.utc),
            model=body.model,artifact_version=version,seed=(body.seed or 41) if neural else None,
            horizon_minutes=body.horizon_minutes,origin=origin,
            target_time=origin+timedelta(minutes=body.horizon_minutes),
            latest_mbps=body.readings[-1].mbps,forecast_mbps=forecast,
            inference_ms=duration,explanation=explanation,warnings=warnings)
        try:
            app.state.store.save(result)
        except sqlite3.Error:
            logger.exception("Could not persist prediction")
            raise HTTPException(503,"Prediction history storage is unavailable")
        return result

    @app.post("/v1/predict",response_model=ForecastResponse,status_code=201)
    def predict(body:ForecastRequest):
        return execute(body)

    @app.post("/v1/explain",response_model=ForecastResponse,status_code=201)
    def explain(body:ForecastRequest):
        return execute(body,force_explain=True)

    @app.get("/v1/predictions",response_model=PredictionHistory)
    def history(limit:int=Query(20,ge=1,le=100),offset:int=Query(0,ge=0)):
        try:
            return app.state.store.history(limit,offset)
        except sqlite3.Error:
            raise HTTPException(503,"Prediction history storage is unavailable")

    @app.get("/v1/predictions/{identifier}",response_model=ForecastResponse)
    def detail(identifier:str):
        try:
            item = app.state.store.get(identifier)
        except sqlite3.Error:
            raise HTTPException(503,"Prediction history storage is unavailable")
        if item is None:
            raise HTTPException(404,"Prediction not found")
        return item

    return app


app = create_app()
