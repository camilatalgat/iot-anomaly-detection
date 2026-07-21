"""FastAPI backend serving the trained anomaly-detection deployment bundle.

Endpoints:
    GET  /health          - API status, loaded model, dataset.
    GET  /models          - available saved models.
    POST /predict-file    - score an uploaded CSV of network records.
    POST /predict-record  - score a single structured record.
    GET  /experiments     - list past experiment runs.

Swagger UI is available at /docs. The API reuses the exact training-time
preprocessing via :class:`~src.iot_anomaly.model_storage.Predictor`.
"""

from __future__ import annotations

import io
import logging
import os
import re
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .config import Config
from .model_storage import Predictor

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]")

app = FastAPI(title="IoT Anomaly Detection API", version="1.0.0")

_CONFIG_PATH = os.environ.get("IOT_CONFIG", "configs/ton_iot.yaml")
_cfg: Config | None = None
_predictor: Predictor | None = None
_load_error: str | None = None


def _get_cfg() -> Config:
    global _cfg
    if _cfg is None:
        _cfg = Config.load(_CONFIG_PATH)
    return _cfg


def _get_predictor() -> Predictor:
    """Lazily load the deployment bundle, caching the Predictor."""
    global _predictor, _load_error
    if _predictor is None:
        try:
            _predictor = Predictor(_get_cfg().get("output.models_dir", "models"))
            _load_error = None
        except Exception as exc:  # surfaced via /health and 503s
            _load_error = str(exc)
            raise
    return _predictor


class RecordRequest(BaseModel):
    """A single network-flow record as feature->value pairs."""

    record: dict[str, float | int | str] = Field(
        ..., description="Feature name to value mapping for one network flow."
    )


@app.get("/health")
def health() -> dict:
    """Return API status, loaded model name and dataset."""
    try:
        pred = _get_predictor()
        return {
            "status": "ok",
            "models_loaded": list(pred.models.keys()),
            "dataset": pred.deployment.get("adapter"),
            "threshold": pred.threshold,
        }
    except Exception:
        return {"status": "degraded", "models_loaded": [],
                "dataset": None, "error": _load_error}


@app.get("/models")
def list_models() -> dict:
    """List the models available in the loaded deployment bundle."""
    pred = _safe_predictor()
    return {"models": list(pred.models.keys()), "weights": pred.weights,
            "threshold": pred.threshold}


@app.get("/experiments")
def list_experiments() -> dict:
    """List available experiment run directories (most recent first)."""
    base = Path(_get_cfg().get("output.base_dir", "outputs")) / "experiment_runs"
    if not base.is_dir():
        return {"experiments": []}
    runs = sorted((p.name for p in base.iterdir() if p.is_dir()), reverse=True)
    return {"experiments": runs}


@app.post("/predict-record")
def predict_record(req: RecordRequest) -> dict:
    """Score a single structured record."""
    pred = _safe_predictor()
    df = pd.DataFrame([req.record])
    try:
        result = pred.predict_frame(df)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}")
    row = result.iloc[0]
    return {
        "anomaly_score": float(row["ensemble_score"]),
        "prediction": "attack" if int(row["prediction"]) == 1 else "normal",
        "prediction_label": int(row["prediction"]),
        "threshold": pred.threshold,
        "per_model_scores": {c[len("score_"):]: float(row[c])
                             for c in result.columns if c.startswith("score_")},
    }


@app.post("/predict-file")
async def predict_file(file: UploadFile = File(...)) -> dict:
    """Score an uploaded CSV file and save results under outputs/predictions/."""
    pred = _safe_predictor()
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 50 MB limit.")
    if not raw.strip():
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")

    try:
        result = pred.predict_frame(df)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}")

    out_dir = Path(_get_cfg().get("output.base_dir", "outputs")) / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = _SAFE_NAME.sub("_", Path(file.filename).name)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"pred_{stamp}_{uuid.uuid4().hex[:8]}_{safe}"
    merged = pd.concat([df.reset_index(drop=True), result], axis=1)
    merged.to_csv(out_path, index=False)

    n_attack = int(result["prediction"].sum())
    return {
        "rows": int(len(result)),
        "predicted_attacks": n_attack,
        "predicted_normal": int(len(result) - n_attack),
        "attack_ratio": round(n_attack / max(len(result), 1), 4),
        "result_file": str(out_path),
    }


def _safe_predictor() -> Predictor:
    """Return the predictor or raise a 503 if the bundle is unavailable."""
    try:
        return _get_predictor()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=503,
            detail=f"No trained model available: {exc}. Run run_pipeline.py first.",
        )
