from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, AwareDatetime, model_validator

ModelName = Literal["xgboost", "xgboost_baseline", "arima", "lstm", "gru",
                    "haar_lstm", "haar_gru", "vmd_lstm", "vmd_gru"]


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timestamp: AwareDatetime
    mbps: Annotated[float, Field(strict=True, ge=0, le=1e9, allow_inf_nan=False)]


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    readings: Annotated[list[Reading], Field(min_length=60, max_length=60)]
    model: ModelName = "xgboost"
    horizon_minutes: Literal[5, 15, 60] = 15
    seed: Literal[41, 42, 43, 44, 45] | None = None
    explain: bool = False

    @model_validator(mode="after")
    def validate_history(self):
        times = [r.timestamp.astimezone(timezone.utc) for r in self.readings]
        if any(t.second or t.microsecond for t in times):
            raise ValueError("Timestamps must align to whole minutes")
        if any(b-a != timedelta(minutes=1) for a,b in zip(times,times[1:])):
            raise ValueError("Readings must be ordered oldest first at one-minute intervals")
        if self.model != "xgboost" and self.horizon_minutes != 15:
            raise ValueError("This model supports only the 15-minute horizon")
        if self.model in ["xgboost","xgboost_baseline","arima"] and self.seed is not None:
            raise ValueError("Seed selection applies only to neural models")
        if self.explain and not self.model.startswith("xgboost"):
            raise ValueError("SHAP explanations are available for XGBoost models")
        return self


class Explanation(BaseModel):
    persistence_mbps: float
    tree_bias_mbps: float
    predicted_change_mbps: float
    contributions_mbps: dict[str, float]
    reconstruction_error_mbps: float
    interpretation: str = "Contributions explain the predicted change. Add the latest reading and tree bias to recover the forecast."


class ForecastResponse(BaseModel):
    id: str
    created_at: datetime
    model: ModelName
    artifact_version: str
    seed: int | None
    horizon_minutes: int
    origin: datetime
    target_time: datetime
    latest_mbps: float
    forecast_mbps: float
    inference_ms: float
    explanation: Explanation | None = None
    warnings: list[str]


class PredictionHistory(BaseModel):
    items: list[ForecastResponse]
    total: int
    limit: int
    offset: int
