"""Read-only model loading with paths resolved relative to the repository."""
from pathlib import Path
import sys
import threading
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/".packages"))
import xgboost as xgb
from recurrent import Predictor
from revised_vmd import decompose, CONFIG
from decomposition import transform
from phase2 import integrate
from backend.schemas import Explanation
from backend.release import VERSION, verified_bytes


class ArtifactUnavailable(Exception):
    pass


class InferenceFailure(Exception):
    pass


class Engine:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.cache = {}
        self.lock = threading.RLock()

    def location(self, name, horizon=15, seed=41):
        exp = self.root/"experiments/cesnet"
        if name == "xgboost":
            return exp/f"horizons/xgboost_{horizon}min.json", VERSION
        if name == "xgboost_baseline":
            return exp/"models_15min/xgboost.json", "baseline-120-rounds-v1"
        if name == "arima":
            return exp/"models_15min/arima.npy", "arima-5-1-0-v1"
        if name.startswith("vmd_"):
            kind = name.split("_")[-1]
            return exp/f"revised_vmd_15min/revised_vmd_{kind}_{seed}.pt", "revised-vmd-convergence-v1"
        folder = "decomposition_15min" if name.startswith("haar_") else "models_15min"
        return exp/f"{folder}/{name}_{seed}.pt", "haar-v1" if name.startswith("haar") else "raw-v1"

    def models(self):
        result = []
        for name in ["xgboost","xgboost_baseline","arima","lstm","gru","haar_lstm","haar_gru","vmd_lstm","vmd_gru"]:
            horizons = [5,15,60] if name == "xgboost" else [15]
            neural = name not in ["xgboost","xgboost_baseline","arima"]
            seeds = list(range(41,46)) if neural else []
            path,version = self.location(name)
            available = all(self.location(name,h,s)[0].is_file()
                            for h in horizons for s in (seeds or [41]))
            if available and name == "xgboost":
                try:
                    for h in horizons:
                        verified_bytes(self.root, self.location(name,h)[0])
                except (OSError, ValueError, KeyError):
                    available = False
            result.append(dict(id=name, artifact_version=version, horizons_minutes=horizons,
                seeds=seeds, default_seed=41 if neural else None, available=available,
                history_minutes=60, units="Mbps", supports_explanation=name.startswith("xgboost"),
                validation_status="Frozen CESNET test evaluated" if name == "xgboost" else "Legacy 15-minute comparison"))
        return result

    def load(self, name, horizon, seed):
        path,version = self.location(name,horizon,seed)
        if path in self.cache:
            return self.cache[path],version
        try:
            if name.startswith("xgboost"):
                artifact = xgb.Booster(params={"nthread":3})
                if name == "xgboost":
                    artifact.load_model(bytearray(verified_bytes(self.root, path)))
                    if artifact.num_boosted_rounds() != 240 or artifact.feature_names != [
                            f"lag_{i}" for i in range(horizon+59,horizon-1,-1)]:
                        raise ValueError("Model schema mismatch")
                else:
                    artifact.load_model(path)
                artifact.set_param({"nthread":3})
            elif name == "arima":
                artifact = np.load(path,allow_pickle=False)
                if artifact.shape != (5,) or not np.isfinite(artifact).all():
                    raise ValueError("Invalid coefficients")
            else:
                state = torch.load(path,map_location="cpu",weights_only=True)
                if name.startswith("vmd_") and state["config"] != CONFIG:
                    raise ValueError("Transform version differs")
                kind = name.split("_")[-1]
                if state["kind"] != kind or state["seed"] != seed:
                    raise ValueError("Checkpoint identity differs")
                channels = 3 if "_" in name else 1
                net = Predictor(kind,channels)
                net.load_state_dict(state["weights"])
                net.eval()
                artifact = (net,state)
        except (OSError,ValueError,KeyError,RuntimeError,EOFError,xgb.core.XGBoostError) as exc:
            raise ArtifactUnavailable("Model artifact could not be loaded") from exc
        self.cache[path] = artifact
        return artifact,version

    def forecast(self, name, values, horizon=15, seed=None, explain=False):
        # Shared predictors and library calls are serialized for this local service.
        with self.lock:
            artifact,version = self.load(name,horizon,seed or 41)
            x = np.asarray(values,dtype=float)[None]
            explanation = None
            if name.startswith("xgboost"):
                dm = xgb.DMatrix(x,feature_names=[f"lag_{k}" for k in range(horizon+59,horizon-1,-1)])
                delta = float(artifact.predict(dm)[0])
                prediction = float(x[0,-1]+delta)
                if explain:
                    phi = artifact.predict(dm,pred_contribs=True,approx_contribs=False)[0]
                    error = abs(float(phi.sum(dtype=np.float64))-delta)
                    if not np.isfinite(error) or error > .02:
                        raise InferenceFailure("Explanation failed its reconstruction check")
                    explanation = Explanation(persistence_mbps=x[0,-1],tree_bias_mbps=float(phi[-1]),
                        predicted_change_mbps=delta,
                        contributions_mbps={f"lag_{k}":float(v) for k,v in
                            zip(range(horizon+59,horizon-1,-1),phi[:-1])},
                        reconstruction_error_mbps=error)
            elif name == "arima":
                prediction = float(integrate(x,artifact)[0])
            else:
                model,state = artifact
                if name.startswith("vmd_"):
                    bands,diagnostics = decompose(x)
                    if not diagnostics["converged"].all():
                        raise InferenceFailure("VMD did not converge for this history")
                elif name.startswith("haar_"):
                    bands = transform(x,"haar")
                else:
                    bands = x
                with torch.inference_mode():
                    z = (torch.tensor(bands,dtype=torch.float32)-state["mean"])/state["std"]
                    scale = state["scale"] if "_" in name else state["std"]
                    delta = model(z)*scale
                    prediction = float((torch.tensor(x[:,-1],dtype=torch.float32)+delta).item())
            if not np.isfinite(prediction):
                raise InferenceFailure("Model produced a non-finite forecast")
            return prediction,explanation,version
